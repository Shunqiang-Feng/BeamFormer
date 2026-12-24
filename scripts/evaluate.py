"""Compare trained models on CSI test data and on synthesized scenes.

    python -m scripts.evaluate --csi-root /path/to/processed-csi --out results.json \
        otf=saved_models/otf/co_train csi=saved_models/csi/co_train

The score is the beam-selection loss: the RSS lost, in dB, by using the predicted direction instead
of the best of all directions on the model's grid. "sweep" is the usual alternative at the same cost: point
as many beams as the model measures in evenly spread directions and keep the strongest.
CSI is only used for models of its own array. --split test is never used in training.
"""

import argparse
import json
from types import SimpleNamespace

import numpy as np
import torch

from beamformer import BeamFormer
from beamformer.dataset import simulated_csi_dataset
from beamformer.otf import OnTheFlyRSSGenerator
from beamformer.utils import get_uniform_samples, normalize_weights, steering_vector_matrix_single_f
from configs.array import rectangular_layout
from configs.submodules import dataset

RSS_ERRORS_DB = (0.5, 1, 2, 3)


def statistics(loss):
    return {"mean": float(loss.mean()), **{f"p{q}": float(np.percentile(loss, q)) for q in (50, 90, 95, 99)},
            "max": float(loss.max()), "within_1db": float((loss <= 1).mean()), "within_3db": float((loss <= 3).mean()),
            "samples": len(loss)}


def pointing_beams(model):
    beams = [steering_vector_matrix_single_f(model.array, np.radians([theta]), np.radians([phi]))[:, 0, 0]
             for phi, theta in get_uniform_samples(model.num_beams, model.thetas[-1])]
    return np.stack(beams).astype(np.complex64)


def codebooks(models, device):
    books = {}
    for name, model in models.items():
        for kind, beams in (("beams", model.beams()), ("grid", model._directions), ("sweep", pointing_beams(model))):
            books[name, kind] = normalize_weights(torch.as_tensor(beams, device=device))
    return books


def collect(models, books, batches):
    """RSS of every codebook; ``batches`` yields functions from beams to [batch, beams]."""
    parts = {key: [] for key in books}
    shared = {}
    for rss in batches:
        shared.clear()
        for key, beams in books.items():
            mark = (key[1], len(beams), beams.sum().item()) if key[1] != "beams" else key
            if mark not in shared:
                shared[mark] = rss(beams).double().cpu().numpy()
            parts[key].append(shared[mark])
    return {key: np.concatenate(value) for key, value in parts.items()}


def predict(model, rss, batch=64):
    return np.concatenate([model.predict(rss[i:i + batch]).spectrum.reshape(len(rss[i:i + batch]), -1).argmax(1)
                           for i in range(0, len(rss), batch)])


def score(models, rss, seed=0):
    report, losses = {}, {}
    for name, model in models.items():
        beams, grid, sweep = (rss[name, kind] for kind in ("beams", "grid", "sweep"))
        best, rows = grid.max(axis=1), np.arange(len(grid))
        loss = lambda choice: 10 * np.log10(best / np.maximum(grid[rows, choice], best * 1e-10))
        losses[name] = loss(predict(model, beams))
        rng = np.random.default_rng(seed)
        report[name] = {"model": statistics(losses[name]),
                        "sweep": statistics(np.maximum(0, 10 * np.log10(best / sweep.max(axis=1)))),
                        "rss_error_db": {str(sigma): statistics(loss(predict(model, beams * 10 ** (rng.normal(0, sigma, beams.shape) / 10))))
                                         for sigma in RSS_ERRORS_DB}}
    return report, losses


@torch.no_grad()
def csi_batches(root, split, limit, workers, device):
    data = simulated_csi_dataset(root, split, rectangular_layout(16, 16))
    chosen = np.sort(np.random.default_rng(0).permutation(len(data))[:limit])
    loader = torch.utils.data.DataLoader(torch.utils.data.Subset(data, chosen.tolist()), batch_size=64, num_workers=workers)
    for csi, _ in loader:
        channel = csi[:, :, 0].to(device)  # the user device has one antenna
        yield lambda beams, channel=channel: (channel @ beams.T).abs().square().mean(dim=1)


def scene_batches(model, count, device):
    scenes = dataset.otf_array(SimpleNamespace(bs_array_layout_wavelength=model.array, num_subcarriers=128)).otf
    generator = OnTheFlyRSSGenerator(array_layout_wavelength=model.array, num_subcarriers=128, max_theta_deg=float(model.thetas[-1]),
                                     device=device, **vars(scenes))
    paths = generator.sample_paths(count, generator=torch.Generator().manual_seed(20260917))
    for start in range(0, count, 128):
        part = paths.subset(torch.arange(start, min(count, start + 128), device=device))
        yield lambda beams, part=part: generator.rss(part, beams[None])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("models", nargs="+", metavar="NAME=FOLDER")
    parser.add_argument("--csi-root")
    parser.add_argument("--split", default="test")
    parser.add_argument("--samples", type=int, default=20_000, help="number of samples of each kind")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--out")
    parser.add_argument("--losses", help="also save the loss of every CSI sample (.npz)")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    models = {name: BeamFormer.from_pretrained(folder, device=device) for name, folder in (m.split("=", 1) for m in args.models)}
    report = {"scenes": {}, "csi": {}}
    for name, model in models.items():
        one = {name: model}
        report["scenes"].update(score(one, collect(one, codebooks(one, device), scene_batches(model, args.samples, device)))[0])
    if args.csi_root:
        square = np.asarray(rectangular_layout(16, 16))
        same = {name: model for name, model in models.items() if np.array_equal(model.array, square)}
        batches = csi_batches(args.csi_root, args.split, args.samples, args.workers, device)
        report["csi"], losses = score(same, collect(same, codebooks(same, device), batches))
        if args.losses:
            np.savez(args.losses, **losses)
    for kind, rows in report.items():
        print(f"\n{kind}: beam-selection loss in dB")
        for name, r in rows.items():
            m, s = r["model"], r["sweep"]
            print(f"  {name:16} mean {m['mean']:.2f}  median {m['p50']:.2f}  p90 {m['p90']:.2f}  p99 {m['p99']:.2f}  within 1 dB {m['within_1db']:.1%}"
                  f"  | sweep mean {s['mean']:.2f} | RSS error " + ", ".join(f"{k} dB: {v['mean']:.2f}" for k, v in r["rss_error_db"].items()))
    if args.out:
        with open(args.out, "w") as stream:
            json.dump(report, stream, indent=1)


if __name__ == "__main__":
    main()
