"""Resumable BeamFormer training on synthesized scenes or simulated CSI.

With ``--data otf`` scenes are synthesized on the GPU every step: an "epoch" is
``samples_per_epoch`` new scenes and only sets the default length of the LR
schedule. With ``--data csi`` an epoch is one pass over the training split of a
CSI dataset. Everything after the RSS of the beams is the same. The run directory (``model_save_path``)
holds full checkpoints, metrics and the run contract:

    checkpoints/step-*/     weights, optimizers, schedulers, progress, RNG per rank
    checkpoints/LATEST.json last complete checkpoint, verified by SHA256 on resume
    metrics/train.jsonl     sample-weighted loss over all ranks, LR, throughput, memory
    metrics/val.jsonl       fixed OTF scenes and a fixed simulated-CSI subset
    metrics/val_full.jsonl  periodic full simulated validation split, per-sample files in val/
    run_config.json         contract; a launch with a different contract is refused

Relaunching the same command resumes from the latest checkpoint. Create
``<model_save_path>/STOP`` (or send SIGTERM/SIGINT/SIGUSR1 to every rank) to
save at the next step and exit with code 3.
"""

import argparse
import copy
import datetime
import glob
import hashlib
import json
import math
import os
import pprint
import random
import shutil
import signal
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from accelerate import Accelerator
from accelerate.utils import broadcast_object_list, gather_object

from beamformer.utils import count_parameters, scale_in_last_dim, load_config, get_log_path, namespace_to_dict, add_thermal_noise, uses_legacy_af_grid
from beamformer.modules import TransformerModel, get_scheduler_by_type
from beamformer.dataset import (
    add_data_arguments,
    csi_batches,
    load_data_process,
    load_train_csi,
    select_data_source,
    simulated_csi_dataset,
)
from beamformer.weight_generator import (
    ParametricGenerator,
    load_predefined_generator,
    transform_weights,
)

EXIT_INTERRUPTED = 3
# Settings that may change between launches of the same run without changing
# the experiment; everything else in the config is part of the contract.
OPERATIONAL_FIELDS = (
    "log_every", "checkpoint_every_hours", "keep_checkpoints", "num_workers", "val_num_workers",
    "val_batch_size",
)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path, value):
    """Write ``value`` atomically."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.tmp")
    with temporary.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)


def append_jsonl(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        stream.write(json.dumps(value, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def code_sha256():
    """Hash of the training code; configs are pinned through the contract instead."""
    digest = hashlib.sha256()
    for path in sorted(Path(__file__).resolve().parent.glob("*.py")):
        digest.update(path.name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def summarize(mse, selection_db):
    """Distribution of per-sample spectrum MSE and beam-selection loss."""
    mse = np.sort(np.asarray(mse, dtype=np.float64))
    selection_db = np.asarray(selection_db, dtype=np.float64)
    worst = mse[-max(1, len(mse) // 100):]
    return {
        "samples": int(len(mse)), "mean": float(mse.mean()), "mean_db": float(10 * np.log10(mse.mean() + 1e-16)),
        "median": float(np.median(mse)), "p90": float(np.quantile(mse, 0.90)),
        "p95": float(np.quantile(mse, 0.95)), "p99": float(np.quantile(mse, 0.99)),
        "worst1pct_mean": float(worst.mean()),
        "selection_loss_db": {
            "mean": float(selection_db.mean()), "median": float(np.median(selection_db)),
            "p90": float(np.quantile(selection_db, 0.90)), "p95": float(np.quantile(selection_db, 0.95)),
            "p99": float(np.quantile(selection_db, 0.99)),
        },
    }


def coherence_regimes(otf_generator, paths):
    """Label each scene by how many range bins its paths span: paths within one bin
    add coherently, paths several bins apart add (nearly) in power."""
    span_bins = otf_generator.span_bins(paths).cpu()
    single = (paths.path_mask.sum(dim=1) == 1).cpu()
    labels = []
    for is_single, bins in zip(single.tolist(), span_bins.tolist()):
        if is_single:
            labels.append("single_path")
        elif bins < 1:
            labels.append("within_1_bin")
        elif bins < 3:
            labels.append("1_to_3_bins")
        else:
            labels.append("over_3_bins")
    return labels


def memory_snapshot(device):
    if device.type != "cuda":
        return {}
    free, total = torch.cuda.mem_get_info(device)
    return {"device_used_fraction": (total - free) / total, "device_used_gib": (total - free) / 2 ** 30,
            "reserved_gib": torch.cuda.memory_reserved(device) / 2 ** 30,
            "max_allocated_gib": torch.cuda.max_memory_allocated(device) / 2 ** 30}


class Trainer:
    def __init__(self, config, calibrate_steps=0, stop_after_steps=0):
        self.config = config
        self.calibrate_steps = calibrate_steps
        self.stop_after_steps = stop_after_steps
        self.log_path = get_log_path()
        self.num_antennas = config.dataset.num_antennas
        self.accelerator = Accelerator(gradient_accumulation_steps=1)
        self.device = self.accelerator.device
        self.world_size = self.accelerator.num_processes
        global_batch = getattr(config.training, "global_batch", None)
        if global_batch:
            # A fixed global batch keeps runs comparable across GPU counts.
            if global_batch % self.world_size:
                raise ValueError(f"global_batch {global_batch} is not divisible by {self.world_size} processes")
            config.training.batch_size = global_batch // self.world_size
        self._set_seeds()
        self.train_csi = load_train_csi(config)

    def log(self, message):
        if self.accelerator.is_main_process:
            message = f"[{datetime.datetime.now().isoformat(timespec='seconds')}] {message}"
            print(message, flush=True)
            with open(self.log_path, 'a') as f:
                f.write(message + '\n')

    def is_generator_ml(self):
        # The ARN config has no scheme; it loads the co-trained ParametricGenerator.
        return getattr(self.config.training, "scheme", "co-train") == "co-train"

    def initialize_generator(self):
        sample_num = self.config.assumption.sample_num
        if self.is_generator_ml():
            generator = ParametricGenerator(sample_num, self.num_antennas,
                                            phase_only=getattr(self.config.generator, "phase_only", True))
            if self.config.generator.generator_pretrained_model:
                generator.load_state_dict(
                    torch.load(
                        self.config.generator.generator_pretrained_model,
                        map_location="cpu",
                        weights_only=True,
                    )
                )
                self.log(
                    f"Generator loaded from {self.config.generator.generator_pretrained_model}"
                )
            if self.accelerator.is_main_process:
                count_parameters(generator, "Generator")
            return generator
        if self.config.training.scheme == "pre-defined":
            return load_predefined_generator(self.config, self.device)
        raise ValueError(f"Unsupported training scheme: {self.config.training.scheme}")

    def initialize_estimator(self):
        cfg = self.config.estimator
        estimator = TransformerModel(estimator_config=cfg)
        if cfg.estimator_pretrained_model:
            if not os.path.exists(cfg.estimator_pretrained_model):
                raise FileNotFoundError(f"{cfg.estimator_pretrained_model} not found; train stage 1 (pre_train) first")
            legacy = getattr(self.config.assumption, "legacy_af_grid", False)
            if uses_legacy_af_grid(cfg.estimator_pretrained_model) != legacy:
                raise ValueError(
                    f"{cfg.estimator_pretrained_model} was trained with legacy_af_grid={not legacy}, but this "
                    f"config uses {legacy}; retrain stage 1 or set assumption.legacy_af_grid={not legacy}"
                )
            estimator.load_state_dict(torch.load(cfg.estimator_pretrained_model, map_location="cpu", weights_only=True))
            self.log(f"Estimator loaded from {cfg.estimator_pretrained_model}")
        if self.accelerator.is_main_process:
            count_parameters(estimator, "Estimator")
        precision = getattr(self.config.training, "precision", "bf16")
        if precision not in ("fp32", "bf16"):
            raise ValueError(f"Unsupported precision: {precision}")
        estimator.amp_dtype = torch.bfloat16 if precision == "bf16" else None
        return estimator.to(self.device)

    def save_model(self, model, name):
        path = os.path.join(self.config.training.model_save_path, f"{name}.pth")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model_files = sorted(
            glob.glob(os.path.join(self.config.training.model_save_path, "*.pth")),
            key=os.path.getmtime
        )
        if len(model_files) >= 2:
            oldest_file = model_files[0]
            os.remove(oldest_file)
            self.log(f"Deleted old model: {oldest_file}")
        self.accelerator.save(model.state_dict(), path)
        self.log(f"Model saved at {path}")

    def _check_model_exist(self, path, size_kb=10):
        if not os.path.exists(path) or not os.path.isdir(path):
            return False
        total_size = 0
        for root, _, files in os.walk(path):
            for f in files:
                try:
                    total_size += os.path.getsize(os.path.join(root, f))
                except OSError:
                    continue
        return total_size > size_kb * 1024

    def _loss_fun(self, tensor_gt, tensor_pred):
        mse = torch.nn.MSELoss()
        mse_loss_as = mse(tensor_gt, tensor_pred)
        mse_loss_as_db = 10 * torch.log10(mse_loss_as + 1e-16)
        return mse_loss_as, mse_loss_as_db

    # ----- forward ----------------------------------------------------------------------------
    def _beam_weights(self, generator, batch_size):
        if self.is_generator_ml():
            # ParametricGenerator only reads the batch size of its input.
            raw_weights = generator(torch.empty(batch_size, 0, device=self.device))
            weights_out, _ = transform_weights(raw_weights)
        else:
            weights_out, _ = generator.generate(batch_size=batch_size)
        return weights_out

    def _spectrum_loss(self, weights, sample_rss, query_rss, estimator):
        """Per-sample spectrum MSE (its batch mean is the original MSELoss), plus the
        normalized query RSS and prediction for beam-selection metrics."""
        scale = torch.max(sample_rss, dim=1, keepdim=True).values
        sample_rss = (sample_rss / scale).to(torch.float32)
        query_rss = (query_rss / scale).to(torch.float32)
        # Every scene in a batch shares the beams, so their array factor is encoded once.
        sample_pos_enc = self.dp.generate_sample_position_encoding(weights[:1]).to(torch.float32)
        label_gt, _ = scale_in_last_dim(query_rss)
        pred_rss, _ = estimator(sample_rss, sample_pos_enc, self.query_pos_enc)
        return ((label_gt - pred_rss) ** 2).mean(dim=-1), query_rss, pred_rss

    # ----- training data ----------------------------------------------------------------------
    def _csi_to_device(self, csi):
        csi = csi.to(self.device, non_blocking=True)
        ds = self.config.dataset
        if ds.add_noise:
            bandwidth = ds.subcarrier_spacing_hz or 240e3  # per subcarrier; 240 kHz in the published CSI
            csi = torch.stack([add_thermal_noise(sample, bandwidth, ds.snr_min) for sample in csi])
        return csi

    def _training_csi(self):
        """Endless CSI batches, starting after the steps already taken; None for OTF scenes."""
        if self.train_csi is None:
            while True:
                yield None
        tc = self.config.training
        epoch, taken = divmod(self.progress["step"], self.steps_per_epoch)
        while True:
            loader = torch.utils.data.DataLoader(
                self.train_csi, num_workers=tc.num_workers, pin_memory=self.device.type == "cuda",
                batch_sampler=csi_batches(len(self.train_csi), tc.batch_size, self.accelerator.process_index,
                                          self.world_size, tc.random_seed, epoch, taken),
                generator=torch.Generator(),  # leaves the training RNG alone, so resuming stays exact
            )
            for csi, _ in loader:
                yield self._csi_to_device(csi)
            epoch, taken = epoch + 1, 0

    def _training_rss(self, weights, csi):
        if csi is None:
            return self.dp.generate_otf_rss(weights)
        return self.dp.generate_sample_rss(csi, weights), self.dp.generate_query_rss(csi)

    # ----- distributed helpers ----------------------------------------------------------------
    def _all_reduce(self, values, op):
        tensor = torch.tensor(values, dtype=torch.float64, device=self.device)
        if self.world_size > 1:
            dist.all_reduce(tensor, op=op)
        return tensor.tolist()

    def _broadcast(self, value):
        return broadcast_object_list([value], from_process=0)[0] if self.world_size > 1 else value

    def _gather(self, values):
        return gather_object(values) if self.world_size > 1 else list(values)

    # ----- setup ------------------------------------------------------------------------------
    @property
    def run_dir(self):
        return Path(self.config.training.model_save_path)

    @property
    def checkpoints(self):
        return self.run_dir / "checkpoints"

    def _schedule(self):
        """Global batch and LR-schedule length from the actual number of processes."""
        tc = self.config.training
        global_batch = tc.batch_size * self.world_size
        steps_per_epoch = self.config.dataset.samples_per_epoch // global_batch
        if steps_per_epoch < 1:
            raise ValueError("an epoch is smaller than one global batch")
        total = getattr(tc, "total_steps", None) or tc.epochs * steps_per_epoch
        if self.calibrate_steps:
            total = self.calibrate_steps
        return global_batch, steps_per_epoch, int(total)

    def _contract(self):
        config = namespace_to_dict(copy.deepcopy(self.config))
        for field in OPERATIONAL_FIELDS:
            config["training"].pop(field, None)
        # run_config.json is shared with the weights, so it holds no paths, which may name users or machines.
        # Fingerprints pin the datasets, and hashes the pretrained weights.
        config["dataset"].pop("csi_root", None)
        for field in ("sim_val_root", "model_save_path"):
            config["training"].pop(field, None)
        pretrained = {}
        for section in ("estimator", "generator"):
            path = config[section].pop(f"{section}_pretrained_model", None)
            pretrained[section] = sha256_file(path) if path else None
        contract = {"config": config, "world_size": self.world_size, "global_batch": self.global_batch,
                    "total_steps": self.total_steps, "code_sha256": code_sha256(),
                    "pretrained_sha256": pretrained,
                    "train_csi_fingerprint": self.train_csi.fingerprint if self.train_csi else None,
                    "sim_val_fingerprint": self.sim_val.fingerprint if self.sim_val else None}
        # Round-trip so tuples compare equal to the lists read back from run_config.json.
        return json.loads(json.dumps(contract))

    def build(self):
        tc = self.config.training
        self.global_batch, self.steps_per_epoch, self.total_steps = self._schedule()

        self.dp = load_data_process(self.config, device=self.device)
        self.query_pos_enc = self.dp.generate_query_position_encoding(batch_size=1).to(torch.float32)
        generator = self.initialize_generator()
        estimator = self.initialize_estimator()
        self.parameters = {"estimator": sum(p.numel() for p in estimator.parameters())}
        self.optimizer_estimator = torch.optim.AdamW(
            estimator.parameters(), lr=tc.lr_estimator, weight_decay=0.01
        )
        warmup_steps = int(tc.warmup_ratio * self.total_steps)
        self.scheduler_estimator = get_scheduler_by_type(self.optimizer_estimator, warmup_steps, self.total_steps)
        self.optimizer_generator = None
        self.scheduler_generator = None
        if self.is_generator_ml():
            self.parameters["generator"] = sum(p.numel() for p in generator.parameters())
            self.optimizer_generator = torch.optim.AdamW(
                generator.parameters(), lr=tc.lr_generator, weight_decay=0.01
            )
            self.scheduler_generator = get_scheduler_by_type(
                self.optimizer_generator, warmup_steps, self.total_steps
            )
            (self.generator_ddp, self.estimator_ddp, self.optimizer_generator,
             self.optimizer_estimator) = self.accelerator.prepare(
                generator, estimator, self.optimizer_generator, self.optimizer_estimator
            )
            self.generator = self.accelerator.unwrap_model(self.generator_ddp)
        else:
            self.estimator_ddp, self.optimizer_estimator = self.accelerator.prepare(
                estimator, self.optimizer_estimator
            )
            self.generator = self.generator_ddp = generator
        self.estimator = self.accelerator.unwrap_model(self.estimator_ddp)

        sim_root = getattr(tc, "sim_val_root", None)
        if not sim_root and self.train_csi is not None and (Path(self.config.dataset.csi_root) / "shards").is_dir():
            sim_root = self.config.dataset.csi_root  # a processed dataset has its own validation split
        self.sim_val = None
        if sim_root:
            self.sim_val = simulated_csi_dataset(sim_root, tc.sim_val_split,
                                                 self.config.dataset.bs_array_layout_wavelength)
        self.progress = {"step": 0, "samples_seen": 0, "train_seconds": 0.0,
                         "next_val": tc.val_every_hours * 3600,
                         "next_full_val": tc.full_val_every_hours * 3600,
                         "next_checkpoint": tc.checkpoint_every_hours * 3600}

    # ----- checkpoints ------------------------------------------------------------------------
    def _rng_state(self):
        state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
        if self.device.type == "cuda":
            state["cuda"] = torch.cuda.get_rng_state(self.device)
        return state

    def _set_rng_state(self, state):
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if "cuda" in state:
            torch.cuda.set_rng_state(state["cuda"], self.device)

    def save_checkpoint(self, reason, keep=False):
        """Write to a temporary directory, hash every file, then rename atomically."""
        name = f"step-{self.progress['step']:09d}"
        final, temporary = self.checkpoints / name, self.checkpoints / f".{name}.tmp"
        started = time.monotonic()
        if self.accelerator.is_main_process:
            shutil.rmtree(temporary, ignore_errors=True)
            temporary.mkdir(parents=True)
        self.accelerator.wait_for_everyone()
        torch.save(self._rng_state(), temporary / f"rng-rank-{self.accelerator.process_index}.pt")
        if self.accelerator.is_main_process:
            state = {"estimator": self.estimator.state_dict(),
                     "optimizer_estimator": self.optimizer_estimator.state_dict(),
                     "scheduler_estimator": self.scheduler_estimator.state_dict(),
                     "progress": dict(self.progress)}
            if self.is_generator_ml():
                state.update(generator=self.generator.state_dict(),
                             optimizer_generator=self.optimizer_generator.state_dict(),
                             scheduler_generator=self.scheduler_generator.state_dict())
            torch.save(state, temporary / "state.pt")
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            files = {path.name: {"bytes": path.stat().st_size, "sha256": sha256_file(path)}
                     for path in sorted(temporary.iterdir())}
            write_json(temporary / "COMPLETE.json", {
                "step": self.progress["step"], "progress": self.progress, "reason": reason, "keep": keep,
                "files": files, "saved_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            })
            os.sync()
            if final.exists():
                shutil.rmtree(final)
            temporary.replace(final)
            write_json(self.checkpoints / "LATEST.json", {"checkpoint": name, "step": self.progress["step"]})
            self._prune(keep=name)
            self.log(f"checkpoint {name} ({reason}{', kept' if keep else ''}) "
                     f"in {time.monotonic() - started:.0f}s")
        self.accelerator.wait_for_everyone()

    def _prune(self, keep):
        """Keep the newest ``keep_checkpoints`` recovery checkpoints; daily/final ones stay."""
        recovery = []
        for path in sorted(self.checkpoints.glob("step-*")):
            marker = path / "COMPLETE.json"
            if marker.exists() and not json.loads(marker.read_text())["keep"]:
                recovery.append(path)
        for path in recovery[:-self.config.training.keep_checkpoints]:
            if path.name != keep:
                shutil.rmtree(path)

    def _verified_latest(self):
        pointer = self.checkpoints / "LATEST.json"
        if not pointer.exists():
            return None
        path = self.checkpoints / json.loads(pointer.read_text())["checkpoint"]
        marker = json.loads((path / "COMPLETE.json").read_text())
        for name, expected in marker["files"].items():
            if (path / name).stat().st_size != expected["bytes"] or sha256_file(path / name) != expected["sha256"]:
                raise ValueError(f"{path / name} does not match COMPLETE.json")
        return str(path)

    def write_contract(self):
        """Record the run contract, or refuse to continue a run with a different one."""
        error = None
        if self.accelerator.is_main_process:
            path = self.run_dir / "run_config.json"
            if path.exists():
                previous = json.loads(path.read_text())["contract"]
                if previous != self.contract:
                    changed = sorted(k for k in set(previous) | set(self.contract)
                                     if previous.get(k) != self.contract.get(k))
                    error = f"run_config.json contract differs in {changed}; use a new model_save_path"
            elif self._check_model_exist(str(self.run_dir)):
                error = "You Use An Existing Folder as Save Path"
            else:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                write_json(path, {"contract": self.contract, "parameters": self.parameters,
                                  "steps_per_epoch": self.steps_per_epoch, "torch": torch.__version__,
                                  "created_at": datetime.datetime.now(datetime.timezone.utc).isoformat()})
        error = self._broadcast(error)
        if error:
            raise ValueError(error)

    def resume(self):
        path = None
        if self.accelerator.is_main_process:
            try:
                path = self._verified_latest()
            except Exception as error:  # broadcast the failure so no rank hangs
                path = f"ERROR: {type(error).__name__}: {error}"
        path = self._broadcast(path)
        if path and path.startswith("ERROR: "):
            raise RuntimeError(path[7:])
        if path is None:
            return False
        # Load on CPU: a GPU copy next to the live optimizer would briefly raise peak memory.
        state = torch.load(Path(path) / "state.pt", map_location="cpu", weights_only=False)
        self.estimator.load_state_dict(state["estimator"])
        self.optimizer_estimator.load_state_dict(state["optimizer_estimator"])
        self.scheduler_estimator.load_state_dict(state["scheduler_estimator"])
        if self.is_generator_ml():
            self.generator.load_state_dict(state["generator"])
            self.optimizer_generator.load_state_dict(state["optimizer_generator"])
            self.scheduler_generator.load_state_dict(state["scheduler_generator"])
        self.progress = dict(state["progress"])
        rank_rng = Path(path) / f"rng-rank-{self.accelerator.process_index}.pt"
        self._set_rng_state(torch.load(rank_rng, map_location="cpu", weights_only=False))
        self.log(f"resumed {Path(path).name}: step {self.progress['step']}, "
                 f"{self.progress['train_seconds'] / 3600:.2f} h trained")
        return True

    def export_weights(self):
        """Plain state dicts under the names the next stage's configs load."""
        if self.accelerator.is_main_process:
            self.accelerator.save(self.estimator.state_dict(), self.run_dir / "estimator_epoch_final.pth")
            if self.is_generator_ml():
                self.accelerator.save(self.generator.state_dict(), self.run_dir / "generator_epoch_final.pth")
            self.log(f"final weights exported to {self.run_dir}")

    # ----- validation -------------------------------------------------------------------------
    def _otf_batches(self, indices):
        tc = self.config.training
        batch_size = getattr(tc, "val_batch_size", None) or tc.batch_size
        for start in range(0, len(indices), batch_size):
            ids = indices[start:start + batch_size]
            paths = self.otf_val_paths.subset(torch.as_tensor(ids, device=self.device))
            yield ids, lambda weights, paths=paths: self.dp.generate_otf_rss(weights, paths=paths)

    def _sim_batches(self, indices):
        tc = self.config.training
        loader = torch.utils.data.DataLoader(
            torch.utils.data.Subset(self.sim_val, indices),
            batch_size=getattr(tc, "val_batch_size", None) or tc.batch_size, shuffle=False,
            num_workers=getattr(tc, "val_num_workers", 0), pin_memory=self.device.type == "cuda",
        )
        for csi, ids in loader:
            csi = csi.to(self.device, non_blocking=True)
            yield [self.sim_val.records[i][0] for i in ids.tolist()], lambda weights, csi=csi: (
                self.dp.generate_sample_rss(csi, weights), self.dp.generate_query_rss(csi))

    @torch.no_grad()
    def _validate_set(self, name, indices, batches, per_sample_dir=None, groups=None):
        """Evaluate this rank's share of ``indices``; beams and scenes come from a fixed seed
        inside a forked RNG, so validation neither varies between calls nor disturbs training."""
        tc = self.config.training
        seed = tc.val_seed + self.accelerator.process_index
        records = []
        self.estimator.eval()
        with torch.random.fork_rng(devices=[self.device] if self.device.type == "cuda" else []):
            torch.default_generator.manual_seed(seed)
            if self.device.type == "cuda":
                torch.cuda.manual_seed(seed)
            for ids, make_rss in batches(indices[self.accelerator.process_index::self.world_size]):
                weights = self._beam_weights(self.generator, len(ids))
                sample_rss, query_rss = make_rss(weights)
                mse, query_rss, pred = self._spectrum_loss(weights, sample_rss, query_rss, self.estimator)
                selected = query_rss.gather(1, pred.argmax(dim=1, keepdim=True)).squeeze(1)
                selection_db = 10 * torch.log10(query_rss.amax(dim=1).clamp_min(1e-30) / selected.clamp_min(1e-30))
                records += list(zip(ids, mse.double().cpu().tolist(), selection_db.double().cpu().tolist()))
        self.estimator.train()
        if per_sample_dir is not None:
            per_sample_dir.mkdir(parents=True, exist_ok=True)
            with (per_sample_dir / f"{name}-rank-{self.accelerator.process_index}.jsonl").open("w") as stream:
                for sample_id, mse, selection_db in records:
                    record = {"sample_id": sample_id, "mse": mse, "selection_loss_db": selection_db}
                    if groups is not None:
                        record["group"] = groups[sample_id]
                    stream.write(json.dumps(record) + "\n")
        records = self._gather(records)
        summary = summarize([r[1] for r in records], [r[2] for r in records])
        if groups is not None:
            summary["groups"] = {
                label: summarize([r[1] for r in members], [r[2] for r in members])
                for label in sorted(set(groups))
                if (members := [r for r in records if groups[r[0]] == label])
            }
        return summary

    def validate(self, full):
        tc = self.config.training
        started = time.monotonic()
        step = self.progress["step"]
        out = self.run_dir / "val" / f"full-step-{step:09d}" if full else None
        results = {"otf": self._validate_set("otf", list(range(tc.val_samples)), self._otf_batches, out,
                                             groups=self.otf_val_groups)}
        if self.sim_val is not None:
            if full:
                indices = list(range(len(self.sim_val)))
            else:
                count = min(tc.sim_val_samples, len(self.sim_val))
                order = torch.randperm(len(self.sim_val), generator=torch.Generator().manual_seed(tc.val_seed))
                indices = sorted(order[:count].tolist())
            results["sim"] = self._validate_set("sim", indices, self._sim_batches, out)
        if self.accelerator.is_main_process:
            record = {"step": step, "samples_seen": self.progress["samples_seen"],
                      "train_seconds": self.progress["train_seconds"],
                      "eval_seconds": time.monotonic() - started, **results}
            append_jsonl(self.run_dir / "metrics" / ("val_full.jsonl" if full else "val.jsonl"), record)
            self.log(f"{'full ' if full else ''}validation step {step}: " + ", ".join(
                f"{name} {r['mean_db']:.2f} dB, selection p95 {r['selection_loss_db']['p95']:.2f} dB"
                for name, r in results.items()))

    # ----- training ---------------------------------------------------------------------------
    def train(self):
        tc = self.config.training
        self.build()
        if not self.calibrate_steps:
            self.contract = self._contract()
            self.write_contract()
            if (self.run_dir / "FINISHED.json").exists():
                self.log(f"{self.run_dir} already finished")
                return 0
            self.resume()
        # Fixed validation scenes, identical across restarts and world sizes.
        self.otf_val_paths = self.dp.otf_generator.sample_paths(
            tc.val_samples, generator=torch.Generator().manual_seed(tc.val_seed))
        self.otf_val_groups = coherence_regimes(self.dp.otf_generator, self.otf_val_paths)
        self.log(f"training data: {self.config.dataset.source}, "
                 f"{self.config.dataset.samples_per_epoch} samples per epoch")
        self.log(f"estimator {self.parameters['estimator'] / 1e6:.1f}M params, world {self.world_size}, "
                 f"global batch {self.global_batch}, {self.steps_per_epoch} steps per epoch, "
                 f"{self.total_steps} total steps, budget {getattr(tc, 'budget_hours', None) or 'none'} h, "
                 f"precision {getattr(tc, 'precision', 'bf16')}")

        stop_requested = []
        for signum in (signal.SIGTERM, signal.SIGINT, signal.SIGUSR1):
            signal.signal(signum, lambda *_: stop_requested.append(True))
        stop_file = self.run_dir / "STOP"
        budget_seconds = (getattr(tc, "budget_hours", None) or math.inf) * 3600
        session_start = time.monotonic()
        base_seconds = self.progress["train_seconds"]
        interval = {"loss": torch.zeros((), dtype=torch.float64, device=self.device), "count": 0,
                    "samples": 0, "start": time.monotonic()}
        calibration = []
        if self.progress["step"] == 0 and not self.calibrate_steps:
            self.validate(full=False)  # untrained baseline for the curves
        status = None
        training_csi = self._training_csi()
        while status is None:
            weights = self._beam_weights(self.generator_ddp, tc.batch_size)
            sample_rss, query_rss = self._training_rss(weights, next(training_csi))
            per_sample, _, _ = self._spectrum_loss(weights, sample_rss, query_rss, self.estimator_ddp)
            self.optimizer_estimator.zero_grad(set_to_none=True)
            if self.optimizer_generator is not None:
                self.optimizer_generator.zero_grad(set_to_none=True)
            self.accelerator.backward(per_sample.mean())
            self.accelerator.clip_grad_norm_(self.estimator_ddp.parameters(), 0.5)
            self.optimizer_estimator.step()
            self.scheduler_estimator.step()
            if self.optimizer_generator is not None:
                self.optimizer_generator.step()
                self.scheduler_generator.step()
            interval["loss"] += per_sample.detach().double().sum()
            interval["count"] += per_sample.numel()
            interval["samples"] += self.global_batch
            self.progress["step"] += 1
            self.progress["samples_seen"] += self.global_batch
            step = self.progress["step"]

            if self.stop_after_steps and step == self.stop_after_steps:
                stop_requested.append(True)
            # One small collective per step keeps every rank's stop/timer decision identical.
            flag, elapsed = self._all_reduce(
                [float(bool(stop_requested) or stop_file.exists()), time.monotonic() - session_start],
                op=dist.ReduceOp.MAX)
            self.progress["train_seconds"] = base_seconds + elapsed
            if self.calibrate_steps:
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                calibration.append(time.monotonic())
                if step >= self.calibrate_steps:
                    return self._finish_calibration(calibration)
                continue

            if step % tc.log_every == 0:
                self._log_interval(interval)
            seconds = self.progress["train_seconds"]
            if seconds >= self.progress["next_val"]:
                self.validate(full=False)
                self.progress["next_val"] += tc.val_every_hours * 3600
            full = seconds >= self.progress["next_full_val"]
            if full:
                self.validate(full=True)
                self.progress["next_full_val"] += tc.full_val_every_hours * 3600
            finished = step >= self.total_steps or seconds >= budget_seconds
            periodic = seconds >= self.progress["next_checkpoint"]
            if periodic:
                self.progress["next_checkpoint"] += tc.checkpoint_every_hours * 3600
            if flag or finished or full or periodic:
                self.save_checkpoint("final" if finished else "signal" if flag else "periodic",
                                     keep=full or finished)
            if finished:
                status = "finished"
            elif flag:
                status = "interrupted"

        if status == "finished":
            if interval["count"]:
                self._log_interval(interval)
            self.validate(full=True)
            self.export_weights()
            if self.accelerator.is_main_process:
                write_json(self.run_dir / "FINISHED.json", {"progress": self.progress})
            self.log("Training complete.")
            return 0
        if interval["count"]:
            self._log_interval(interval)
        self.log(f"stopped at step {self.progress['step']}; relaunch the same command to resume")
        return EXIT_INTERRUPTED

    def _log_interval(self, interval):
        loss_sum, count = self._all_reduce([float(interval["loss"]), interval["count"]], op=dist.ReduceOp.SUM)
        seconds = time.monotonic() - interval["start"]
        memory = self._gather([memory_snapshot(self.device)])
        mean = loss_sum / max(count, 1)
        step = self.progress["step"]
        record = {"step": step, "epoch": step / self.steps_per_epoch,
                  "samples_seen": self.progress["samples_seen"], "train_seconds": self.progress["train_seconds"],
                  "lr_estimator": self.scheduler_estimator.get_last_lr()[0],
                  "loss": mean, "loss_db": 10 * math.log10(mean + 1e-16),
                  "samples_per_second": interval["samples"] / max(seconds, 1e-9), "memory": memory}
        if self.scheduler_generator is not None:
            record["lr_generator"] = self.scheduler_generator.get_last_lr()[0]
        if self.accelerator.is_main_process:
            append_jsonl(self.run_dir / "metrics" / "train.jsonl", record)
            used = [m.get("device_used_fraction", 0) for m in memory]
            self.log(f"step {step}/{self.total_steps} epoch {record['epoch']:.2f} loss {mean:.6f} "
                     f"({record['loss_db']:.2f} dB) lr {record['lr_estimator']:.2e} "
                     f"{record['samples_per_second']:.0f} samples/s "
                     f"mem {min(used, default=0):.0%}-{max(used, default=0):.0%}")
        interval.update(loss=torch.zeros_like(interval["loss"]), count=0, samples=0, start=time.monotonic())

    def _finish_calibration(self, times):
        steady = times[len(times) // 2:]
        step_seconds = (steady[-1] - steady[0]) / max(len(steady) - 1, 1)
        # Validation runs beside the live optimizer state; include one batch of each set in the peak.
        tc = self.config.training
        one_batch = list(range((getattr(tc, "val_batch_size", None) or tc.batch_size) * self.world_size))
        self._validate_set("otf", one_batch[:tc.val_samples], self._otf_batches)
        if self.sim_val is not None:
            self._validate_set("sim", one_batch[:len(self.sim_val)], self._sim_batches)
        memory = self._gather([memory_snapshot(self.device)])
        if self.accelerator.is_main_process:
            record = {"batch_size": self.config.training.batch_size, "world_size": self.world_size,
                      "global_batch": self.global_batch, "parameters": self.parameters,
                      "precision": getattr(self.config.training, "precision", "bf16"),
                      "steps": len(times), "step_seconds": step_seconds,
                      "samples_per_second": self.global_batch / step_seconds, "memory": memory,
                      "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else "cpu"}
            self.run_dir.mkdir(parents=True, exist_ok=True)
            write_json(self.run_dir / "calibration.json", record)
            self.log(f"calibration: {step_seconds:.3f}s/step, {record['samples_per_second']:.0f} samples/s, "
                     f"used {[round(m.get('device_used_fraction', 0), 3) for m in memory]}")
        return 0

    def _set_seeds(self):
        seed = self.config.training.random_seed + self.accelerator.process_index
        torch.manual_seed(seed)
        np.random.seed(seed)
        random.seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        if self.accelerator.is_main_process:
            config_dict = namespace_to_dict(self.config)
            config_str = pprint.pformat(config_dict, indent=4, width=100)
            self.log("========== Configuration ==========\n" + config_str + "\n==================================")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Training Script with Config Support")
    parser.add_argument("--config", type=str, default=None, help="name of config file under configs")
    add_data_arguments(parser)
    parser.add_argument("--pretrained-estimator",
                        help="stage-1 weights for co-training, e.g. from the other data source")
    parser.add_argument("--save-path", help="override training.model_save_path (the run directory)")
    parser.add_argument("--batch-size", type=int, help="override the per-GPU training.batch_size")
    parser.add_argument("--precision", choices=("fp32", "bf16"), help="override training.precision")
    parser.add_argument("--total-steps", type=int, help="override training.total_steps (LR-schedule length)")
    parser.add_argument("--budget-hours", type=float, help="override training.budget_hours")
    parser.add_argument("--sim-val-root", help="override training.sim_val_root (simulated validation CSI)")
    parser.add_argument("--calibrate-steps", type=int, default=0,
                        help="run this many steps from scratch, write calibration.json to the save path and exit")
    parser.add_argument("--stop-after-steps", type=int, default=0,
                        help="behave as if STOP appeared at this step (save/resume verification)")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    print(f"You're using config: {args.config}")
    config = load_config(args.config)
    overrides = {"model_save_path": args.save_path, "batch_size": args.batch_size,
                 "precision": args.precision, "sim_val_root": args.sim_val_root,
                 "total_steps": args.total_steps, "budget_hours": args.budget_hours}
    for name, value in overrides.items():
        if value is not None:
            setattr(config.training, name, value)
    if args.batch_size is not None:
        config.training.global_batch = None  # an explicit per-GPU batch (calibration) wins
    select_data_source(config, args.data, args.csi_root, estimator=args.pretrained_estimator)
    trainer = Trainer(config, calibrate_steps=args.calibrate_steps, stop_after_steps=args.stop_after_steps)
    code = trainer.train()
    trainer.accelerator.end_training()
    if dist.is_initialized():
        dist.destroy_process_group()
    return code


if __name__ == "__main__":
    raise SystemExit(main())
