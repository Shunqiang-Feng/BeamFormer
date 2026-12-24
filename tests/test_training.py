import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from accelerate.state import AcceleratorState
from scipy.io import savemat

from beamformer.dataset import csi_batches, load_data_process, select_data_source, simulated_csi_dataset
from beamformer.modules import TransformerModel
from beamformer.otf import OnTheFlyRSSGenerator
from beamformer.train import EXIT_INTERRUPTED, Trainer, coherence_regimes
from beamformer.train_ARN import Trainer as ARNTrainer
from beamformer.utils import load_config, uses_legacy_af_grid
from beamformer.weight_generator import ParametricGenerator, transform_weights
from configs.array import rectangular_layout
from configs.submodules import ARN_model, ARN_training, assumption, dataset, estimator, generator, training


def tiny_config(save_path, rows=2, cols=2, scheme="co-train", **training_overrides):
    array = SimpleNamespace(bs_array_layout_wavelength=rectangular_layout(rows, cols),
                            num_subcarriers=8)
    scene = dataset.otf_array(array)
    scene.samples_per_epoch = 8
    assumption = SimpleNamespace(sample_num=4, angle_steps_theta=3, angle_steps_phi=4,
                                 array_factor_steps_theta=2, array_factor_steps_phi=4, legacy_af_grid=False)
    assumption.angle_spectrum_length = 12
    tc = training.co_train("tiny") if scheme == "co-train" else training.pre_defined("tiny")
    settings = dict(batch_size=2, epochs=3, log_every=1, val_samples=6, val_batch_size=4,
                    model_save_path=str(save_path), val_every_hours=1e9, full_val_every_hours=1e9,
                    checkpoint_every_hours=1e9, val_num_workers=0)
    settings.update(training_overrides)
    for name, value in settings.items():
        setattr(tc, name, value)
    return SimpleNamespace(
        assumption=assumption, dataset=scene,
        estimator=estimator.PerceiverIO(depth=1, array_factor_len=8, dim=16, num_latents=4, latent_dim=16,
                                        cross_heads=2, latent_heads=2),
        generator=generator.parametric_generator() if scheme == "co-train" else generator.random(),
        training=tc,
    )


def run(config, **kwargs):
    return Trainer(config, **kwargs).train()


def losses(run_dir):
    lines = (Path(run_dir) / "metrics/train.jsonl").read_text().splitlines()
    return [json.loads(line)["loss"] for line in lines]


def final_state(run_dir):
    latest = json.loads((Path(run_dir) / "checkpoints/LATEST.json").read_text())["checkpoint"]
    return torch.load(Path(run_dir) / "checkpoints" / latest / "state.pt", weights_only=False)


class GeneratorTests(unittest.TestCase):
    def test_learned_beams_keep_every_antenna_on(self):
        torch.manual_seed(0)
        model = ParametricGenerator(16, 64)
        with torch.no_grad():
            model.weights[0, :4] = torch.tensor([-1e-9, 0.0, 1.0, -7.3])  # edges, and beyond one turn
        weights, active = transform_weights(model())
        self.assertTrue(active.all())
        torch.testing.assert_close(weights.abs(), torch.ones(1, 16, 64))
        # Parameters -1..1 are phases -pi..pi, trainable everywhere.
        expected = torch.exp(1j * torch.pi * model.weights.detach()).view(1, 16, 64)
        torch.testing.assert_close(weights.detach(), expected, atol=1e-5, rtol=0)
        (weights * torch.randn(1, 16, 64)).real.sum().backward()
        self.assertGreater((model.weights.grad != 0).float().mean().item(), 0.99)

    def test_mode_travels_with_the_weights(self):
        for phase_only in (True, False):
            source = ParametricGenerator(4, 6, phase_only=phase_only)
            target = ParametricGenerator(4, 6, phase_only=not phase_only)
            target.load_state_dict(source.state_dict())
            self.assertEqual(target.phase_only, phase_only)
            self.assertTrue(torch.equal(target(), source()))

    def test_older_weights_keep_antenna_switching(self):
        old = {"weights": torch.linspace(-1, 1, 24)[None]}  # as saved before the mode was recorded
        model = ParametricGenerator(4, 6)
        model.load_state_dict(old)
        self.assertEqual(list(old), ["weights"])
        self.assertTrue(torch.equal(model(), torch.tanh(old["weights"]).view(1, 4, 6)))
        self.assertFalse(transform_weights(model())[1].all())


class ResumeTests(unittest.TestCase):
    def test_interrupted_run_resumes_bitwise(self):
        for scheme in ("co-train", "pre-defined"):
            with self.subTest(scheme=scheme), tempfile.TemporaryDirectory() as root:
                straight, resumed = Path(root) / "straight", Path(root) / "resumed"
                self.assertEqual(run(tiny_config(straight, scheme=scheme)), 0)
                self.assertEqual(run(tiny_config(resumed, scheme=scheme), stop_after_steps=5), EXIT_INTERRUPTED)
                self.assertFalse((resumed / "FINISHED.json").exists())
                self.assertEqual(run(tiny_config(resumed, scheme=scheme)), 0)

                self.assertEqual(losses(straight), losses(resumed))
                self.assertEqual(len(losses(straight)), 12)  # 3 epochs x 8 scenes / batch 2
                a, b = final_state(straight), final_state(resumed)
                for name in a["estimator"]:
                    self.assertTrue(torch.equal(a["estimator"][name], b["estimator"][name]), name)
                if scheme == "co-train":
                    self.assertTrue(torch.equal(a["generator"]["weights"], b["generator"]["weights"]))
                    self.assertTrue((straight / "generator_epoch_final.pth").exists())
                self.assertTrue((straight / "estimator_epoch_final.pth").exists())
                lr = [json.loads(l)["lr_estimator"] for l in (straight / "metrics/train.jsonl").read_text().splitlines()]
                self.assertEqual(lr[-1], 0.0)  # cosine schedule reaches zero at the last step

                # Already finished: a relaunch does nothing.
                self.assertEqual(run(tiny_config(straight, scheme=scheme)), 0)
                self.assertEqual(len(losses(straight)), 12)

    def test_changed_contract_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "run"
            run(tiny_config(path), stop_after_steps=2)
            with self.assertRaisesRegex(ValueError, "contract differs"):
                run(tiny_config(path, lr_estimator=2e-5))
            # Operational settings may change.
            self.assertEqual(run(tiny_config(path, log_every=3)), 0)

    def test_run_files_hold_no_paths(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_sim_root(root / "csi")
            (root / "mat").mkdir()
            for i in range(4):
                savemat(root / f"mat/{i}.mat", {"csi": np.ones((128, 2, 256), np.complex64)})
            self.assertEqual(run(tiny_config(root / "pre", rows=16, cols=16, scheme="pre-defined", epochs=1)), 0)
            for name, sim in (("shards", "csi"), ("files", "mat")):
                config = csi_config(root / name, root / "csi", epochs=1, sim_val_root=str(root / sim))
                weights = str(root / "pre/estimator_epoch_final.pth")
                self.assertEqual(run(select_data_source(config, "csi", estimator=weights)), 0)
                for path in (root / name).rglob("*"):
                    if path.is_file():
                        self.assertNotIn(str(root).encode(), path.read_bytes(), path.name)
            # Other weights at the same path are another run.
            torch.save({}, weights)
            trainer = Trainer(config)
            trainer.initialize_estimator = lambda: TransformerModel(config.estimator)
            with self.assertRaisesRegex(ValueError, "pretrained_sha256"):
                trainer.train()

    def test_foreign_folder_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "old"
            path.mkdir()
            (path / "estimator_epoch_final.pth").write_bytes(b"0" * 20000)
            with self.assertRaisesRegex(ValueError, "Existing Folder"):
                run(tiny_config(path))

    def test_stop_file_saves_and_exits(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "run"
            path.mkdir()
            (path / "STOP").touch()
            self.assertEqual(run(tiny_config(path)), EXIT_INTERRUPTED)
            self.assertEqual(json.loads((path / "checkpoints/LATEST.json").read_text())["step"], 1)

    def test_corrupt_checkpoint_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "run"
            run(tiny_config(path), stop_after_steps=2)
            state = path / "checkpoints/step-000000002/state.pt"
            state.write_bytes(state.read_bytes()[:-1] + b"x")
            with self.assertRaisesRegex(RuntimeError, "does not match"):
                run(tiny_config(path))


class ScheduleAndValidationTests(unittest.TestCase):
    def test_schedule_follows_launched_processes(self):
        with tempfile.TemporaryDirectory() as root:
            config = tiny_config(Path(root) / "run", batch_size=1, epochs=2)
            config.dataset.samples_per_epoch = 120
            trainer = Trainer(config)
            trainer.world_size = 6
            self.assertEqual(trainer._schedule(), (6, 20, 40))
            config.training.total_steps = 7
            self.assertEqual(trainer._schedule()[2], 7)

    def test_validation_is_fixed_and_leaves_training_rng_alone(self):
        with tempfile.TemporaryDirectory() as root:
            trainer = Trainer(tiny_config(Path(root) / "run", scheme="pre-defined"))
            trainer.build()
            tc = trainer.config.training
            trainer.otf_val_paths = trainer.dp.otf_generator.sample_paths(
                tc.val_samples, generator=torch.Generator().manual_seed(tc.val_seed))
            trainer.otf_val_groups = coherence_regimes(trainer.dp.otf_generator, trainer.otf_val_paths)
            before = torch.get_rng_state()
            first = trainer._validate_set("otf", list(range(6)), trainer._otf_batches, groups=trainer.otf_val_groups)
            second = trainer._validate_set("otf", list(range(6)), trainer._otf_batches, groups=trainer.otf_val_groups)
            self.assertTrue(torch.equal(before, torch.get_rng_state()))
            self.assertEqual(first, second)
            self.assertEqual(first["samples"], 6)
            self.assertEqual(sum(g["samples"] for g in first["groups"].values()), 6)

    def test_seeded_paths_do_not_depend_on_default_rng(self):
        generator = tiny_config("unused").dataset
        from beamformer.otf import OnTheFlyRSSGenerator
        otf = OnTheFlyRSSGenerator(array_layout_wavelength=generator.bs_array_layout_wavelength,
                                   num_subcarriers=8, max_theta_deg=90)
        torch.manual_seed(1)
        a = otf.sample_paths(5, generator=torch.Generator().manual_seed(9))
        torch.manual_seed(2)
        b = otf.sample_paths(5, generator=torch.Generator().manual_seed(9))
        self.assertTrue(torch.equal(a.complex_amp, b.complex_amp))
        self.assertTrue(torch.equal(a.subset([4, 0]).range_bins, a.range_bins[[4, 0]]))

    def test_shared_position_encoding_broadcasts(self):
        torch.manual_seed(3)
        model = TransformerModel(tiny_config("unused").estimator)
        rss = torch.rand(3, 4)
        sample_enc, query_enc = torch.rand(1, 4, 8), torch.rand(1, 12, 8)
        shared, _ = model(rss, sample_enc, query_enc)
        expanded, _ = model(rss, sample_enc.expand(3, -1, -1), query_enc.expand(3, -1, -1))
        torch.testing.assert_close(shared, expanded)

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_pretrained_weights_load_on_cpu(self):
        # Every rank loads the stage-1 weights; GPU tensors would all land on the first device.
        with tempfile.TemporaryDirectory() as root:
            config = tiny_config(Path(root) / "run")
            weights = Path(root) / "estimator.pth"
            torch.save({k: v.cuda() for k, v in TransformerModel(config.estimator).state_dict().items()}, weights)
            config.estimator.estimator_pretrained_model = str(weights)
            config.assumption.legacy_af_grid = True  # weights without a run_config.json
            # A rank whose device is not the one the weights were saved from (here: the CPU).
            AcceleratorState._reset_state(True)
            self.addCleanup(AcceleratorState._reset_state, True)
            with mock.patch.dict(os.environ, {"ACCELERATE_USE_CPU": "true"}):
                trainer = Trainer(config)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            estimator = trainer.initialize_estimator()
            self.assertEqual(torch.cuda.max_memory_allocated(), before)
            self.assertEqual({p.device.type for p in estimator.parameters()}, {"cpu"})

    def test_default_recipe_is_three_chained_stages(self):
        stage1, stage2, stage3 = (load_config(name) for name in ("pre_train", "co_train", "arn"))
        self.assertEqual((stage1.training.scheme, stage1.training.epochs), ("pre-defined", 3))
        self.assertEqual((stage2.training.scheme, stage2.training.epochs), ("co-train", 30))
        for stage in (stage1, stage2, stage3):
            otf = stage.dataset.otf
            self.assertEqual((otf.min_paths, otf.max_paths), (1, 25))
            self.assertEqual((otf.spread_bins_min, otf.spread_bins_max), (0.03, None))
        # Same optimizer steps as 30 epochs over the 900,881-sample CSI training split.
        steps = stage2.dataset.samples_per_epoch // (4 * stage2.training.batch_size) * stage2.training.epochs
        self.assertEqual(steps, 56_280)
        self.assertEqual(stage2.estimator.estimator_pretrained_model,
                         f"{stage1.training.model_save_path}/estimator_epoch_final.pth")
        self.assertEqual(stage3.generator.generator_pretrained_model,
                         f"{stage2.training.model_save_path}/generator_epoch_final.pth")

        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            self.assertEqual(run(tiny_config(root / "pre", scheme="pre-defined", epochs=1)), 0)
            joint = tiny_config(root / "co", epochs=1)
            joint.estimator.estimator_pretrained_model = str(root / "pre/estimator_epoch_final.pth")
            self.assertEqual(run(joint), 0)
            arn = tiny_config("unused")
            del arn.estimator
            arn.generator.generator_pretrained_model = str(root / "co/generator_epoch_final.pth")
            arn.arn_model = ARN_model.typical_ARN()
            arn = ARN_training.add_train_ARN(arn, config_name="tiny")
            arn.training.batch_size, arn.training.epochs = 2, 1
            arn.training.model_save_path = str(root / "arn")
            ARNTrainer(arn).train()
            weights = torch.load(root / "arn/model_epoch_final.pth", weights_only=True)
            self.assertTrue(all(torch.isfinite(v).all() for v in weights.values()))

    def test_training_scenes_never_repeat(self):
        drawn, sample_paths = [], OnTheFlyRSSGenerator.sample_paths

        def record(self, batch_size, generator=None):
            paths = sample_paths(self, batch_size, generator=generator)
            if generator is None:  # training scenes; validation uses a seeded generator
                drawn.append(paths.theta_rad[:, 0].cpu())
            return paths

        seeds = [load_config(name).training.random_seed for name in ("pre_train", "co_train", "arn")]
        self.assertGreater(min(abs(a - b) for i, a in enumerate(seeds) for b in seeds[:i]), 1000)
        with tempfile.TemporaryDirectory() as root, mock.patch.object(OnTheFlyRSSGenerator, "sample_paths", record):
            for scheme in ("pre-defined", "co-train"):
                self.assertEqual(run(tiny_config(Path(root) / scheme, scheme=scheme, epochs=5)), 0)
        scenes = torch.cat(drawn)
        self.assertEqual(len(scenes), 80)  # 2 stages x 5 epochs x 8 scenes
        self.assertEqual(len(scenes.unique()), 80)

    def test_af_grid_follows_the_weights(self):
        with tempfile.TemporaryDirectory() as root:
            stage1 = Path(root) / "stage1"
            self.assertEqual(run(tiny_config(stage1, scheme="pre-defined", epochs=1)), 0)
            weights = stage1 / "estimator_epoch_final.pth"
            self.assertFalse(uses_legacy_af_grid(weights))
            stage2 = tiny_config(Path(root) / "stage2", epochs=1)
            stage2.estimator.estimator_pretrained_model = str(weights)
            self.assertEqual(run(stage2), 0)

            (stage1 / "run_config.json").unlink()  # as for weights older than the record
            self.assertTrue(uses_legacy_af_grid(weights))
            mixed = tiny_config(Path(root) / "mixed", epochs=1)
            mixed.estimator.estimator_pretrained_model = str(weights)
            with self.assertRaisesRegex(ValueError, "legacy_af_grid"):
                run(mixed)

    def test_max_rss_direction_uses_inclusive_theta_grid(self):
        dp = load_data_process(tiny_config("unused"), "cpu")
        steering = torch.from_numpy(dp.antenna_info.generate_toward_angles([44 * 90 / 89], [90.0])).reshape(1, 1, 1, 4)
        # The channel matches grid point 44 of 90 theta values spanning [0, 90] inclusive.
        csi = steering.conj().to(torch.complex64)
        _, _, theta, spectrum = dp.generate_max_rss(csi, return_direction=True)
        self.assertEqual(spectrum.shape, (1, 360, 90))
        self.assertAlmostEqual(theta.item(), 44 * 90 / 89, places=4)

    def test_bf16_trunk_keeps_float32_output(self):
        model = TransformerModel(tiny_config("unused").estimator)
        model.amp_dtype = torch.bfloat16
        output, _ = model(torch.rand(2, 4), torch.rand(1, 4, 8), torch.rand(1, 12, 8))
        self.assertEqual(output.dtype, torch.float32)


def write_sim_root(root, extra_train=0, shape=(128, 2, 256)):
    """A processed-dataset layout with two verified shards and an unverified one."""
    rng = np.random.default_rng(0)
    for shard, verified in (("shard-00001", True), ("shard-00000", True), ("shard-00002", False)):
        path = Path(root) / "shards" / shard
        (path / "csi").mkdir(parents=True)
        lines = []
        for number, split in enumerate(("validation", "train", "validation") + ("train",) * extra_train):
            name = f"{shard}-s{number}"
            csi = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)
            savemat(path / "csi" / f"{name}.mat", {"csi": csi})
            lines.append(json.dumps({"sample_id": name, "split": split, "csi_file": f"csi/{name}.mat"}))
        (path / "samples.jsonl").write_text("\n".join(lines) + "\n")
        if verified:
            (path / "EXTRACTED.json").write_text("{}")


class SimValidationTests(unittest.TestCase):
    def test_index_uses_verified_shards_and_split(self):
        with tempfile.TemporaryDirectory() as root:
            write_sim_root(root)
            data = simulated_csi_dataset(root, "validation")
            self.assertEqual([r[0] for r in data.records],
                             ["shard-00000-s0", "shard-00000-s2", "shard-00001-s0", "shard-00001-s2"])
            csi, index = data[1]
            self.assertEqual(tuple(csi.shape), (128, 2, 256))
            self.assertEqual(index, 1)

    def test_training_reports_otf_and_sim_validation(self):
        with tempfile.TemporaryDirectory() as root:
            write_sim_root(Path(root) / "sim")
            run_dir = Path(root) / "run"
            config = tiny_config(run_dir, rows=16, cols=16, epochs=1, sim_val_root=str(Path(root) / "sim"),
                                 sim_val_samples=3)
            config.dataset.num_subcarriers = 128
            self.assertEqual(run(config), 0)
            val = [json.loads(l) for l in (run_dir / "metrics/val.jsonl").read_text().splitlines()]
            self.assertEqual(val[0]["step"], 0)
            self.assertEqual((val[0]["otf"]["samples"], val[0]["sim"]["samples"]), (6, 3))
            full = json.loads((run_dir / "metrics/val_full.jsonl").read_text())
            self.assertEqual(full["sim"]["samples"], 4)
            self.assertEqual(sum(g["samples"] for g in full["otf"]["groups"].values()), 6)
            per_sample = (run_dir / f"val/full-step-{full['step']:09d}/sim-rank-0.jsonl").read_text().splitlines()
            self.assertEqual(len(per_sample), 4)
            contract = json.loads((run_dir / "run_config.json").read_text())["contract"]
            self.assertIsNotNone(contract["sim_val_fingerprint"])


def csi_config(run_dir, csi_root, **overrides):
    config = tiny_config(run_dir, rows=16, cols=16, **overrides)
    config.dataset.source, config.dataset.csi_root = "csi", str(csi_root)
    return config


class DataSourceTests(unittest.TestCase):
    def test_csi_batches_cover_an_epoch_once_and_resume(self):
        ranks = [csi_batches(50, 4, rank, 3, seed=7, epoch=2) for rank in range(3)]
        used = [i for rank in ranks for batch in rank for i in batch]
        self.assertEqual([len(rank) for rank in ranks], [4, 4, 4])
        self.assertEqual(len(set(used)), 48)  # the incomplete last global batch is dropped
        self.assertEqual(csi_batches(50, 4, 1, 3, seed=7, epoch=2, start=3), ranks[1][3:])
        self.assertNotEqual(csi_batches(50, 4, 1, 3, seed=7, epoch=3), ranks[1])

    def test_csi_training_resumes_bitwise(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_sim_root(root / "csi", extra_train=2)  # 6 training samples: 3 steps per epoch
            for scheme, noise in (("pre-defined", False), ("co-train", True)):
                with self.subTest(scheme=scheme):
                    def config(name):
                        c = csi_config(root / scheme / name, root / "csi", scheme=scheme, num_workers=2)
                        c.dataset.add_noise, c.dataset.snr_min = noise, 10
                        return c
                    self.assertEqual(run(config("straight")), 0)
                    self.assertEqual(run(config("resumed"), stop_after_steps=4), EXIT_INTERRUPTED)  # mid-epoch
                    (root / "csi").rename(root / "moved")  # the dataset may move between launches
                    moved = config("resumed")
                    moved.dataset.csi_root = str(root / "moved")
                    self.assertEqual(run(moved), 0)
                    (root / "moved").rename(root / "csi")
                    self.assertEqual(losses(root / scheme / "straight"), losses(root / scheme / "resumed"))
                    self.assertEqual(len(losses(root / scheme / "straight")), 9)
                    full = json.loads((root / scheme / "straight/metrics/val_full.jsonl").read_text())
                    self.assertEqual((full["otf"]["samples"], full["sim"]["samples"]), (6, 4))

    def test_csi_training_uses_the_training_split(self):
        with tempfile.TemporaryDirectory() as root:
            write_sim_root(root, extra_train=1)
            trainer = Trainer(csi_config(Path(root) / "run", root, batch_size=1))
            trainer.steps_per_epoch, trainer.progress = 4, {"step": 0}
            self.assertEqual([r[0] for r in trainer.train_csi.records],
                             ["shard-00000-s1", "shard-00000-s3", "shard-00001-s1", "shard-00001-s3"])
            stream = trainer._training_csi()
            sums = [next(stream).abs().sum().item() for _ in range(8)]
            self.assertEqual(len(set(sums[:4])), 4)
            self.assertEqual(sorted(sums[:4]), sorted(sums[4:]))

    def test_both_sources_give_the_same_rss(self):
        dp = load_data_process(tiny_config("unused", rows=16, cols=16), "cpu")
        torch.manual_seed(5)
        paths = dp.otf_generator.sample_paths(3)
        otf = dp.otf_generator
        delay = otf.subcarrier_phase(paths)
        csi = torch.einsum("bp,bpf,bpa->bfa", paths.complex_amp, delay, otf._path_response(paths))[:, :, None]
        weights = torch.polar(torch.ones(3, 4, 256), 6.28 * torch.rand(3, 4, 256))
        sample, query = dp.generate_otf_rss(weights, paths=paths)
        torch.testing.assert_close(dp.generate_sample_rss(csi, weights), sample, rtol=1e-3, atol=1e-6)
        torch.testing.assert_close(dp.generate_query_rss(csi), query, rtol=1e-3, atol=1e-4)

    def test_subcarrier_spacing_is_optional_and_leaves_scenes_alone(self):
        def scenes(**settings):
            array = SimpleNamespace(bs_array_layout_wavelength=rectangular_layout(2, 2), num_subcarriers=8, **settings)
            config = tiny_config("unused")
            config.dataset = dataset.otf_array(array)
            otf = load_data_process(config, "cpu").otf_generator
            return otf.sample_paths(16, generator=torch.Generator().manual_seed(3)).range_bins
        self.assertTrue(torch.equal(scenes(), scenes(subcarrier_spacing_hz=5e6)))

    def test_csi_of_another_array_points_the_right_way(self):
        rows, cols, spacing, theta, phi = 8, 4, 0.6, 9, 13  # M_tx, N_tx; grid indices of the only path
        layout = rectangular_layout(rows, cols, spacing)
        array = SimpleNamespace(bs_array_layout_wavelength=layout, num_subcarriers=8)
        config = SimpleNamespace(assumption=assumption.beam64(), dataset=dataset.otf_array(array))
        dp = load_data_process(config, "cpu")
        t, p = np.deg2rad(theta * 90 / 19), np.deg2rad(phi * 360 / 80)
        # Antenna positions as generate_array.m of BeamFormer-Dataset builds them: meshgrid, then (:).
        y, z = np.meshgrid(np.arange(cols) * spacing, np.arange(rows) * spacing)
        y, z = y.ravel(order="F") - y.mean(), z.ravel(order="F") - z.mean()
        tx = np.exp(2j * np.pi * (np.sin(t) * np.cos(p) * y + np.sin(t) * np.sin(p) * z))
        for rx in (1, 2):
            csi = np.broadcast_to(tx, (5, rx, rows * cols)).squeeze()
            with self.subTest(rx=rx), tempfile.TemporaryDirectory() as root:
                folder = Path(root) / "t8x4_r2x1_csi"
                folder.mkdir()
                savemat(folder / "a.mat", {"csi": csi})
                loaded = simulated_csi_dataset(root, "train", layout)[0][0]
                self.assertEqual(tuple(loaded.shape), (5, rx, 32))
                rss = dp.generate_query_rss(loaded[None])[0]
                self.assertEqual(rss.argmax().item(), phi * 20 + theta)
                self.assertAlmostEqual(rss.max().item(), 32, places=3)
                # The same CSI in the order of a shuffled layout, with and without the toolbox's order.
                order = np.random.default_rng(1).permutation(32)
                shuffled = np.asarray(layout)[order]
                torch.testing.assert_close(simulated_csi_dataset(root, "train", shuffled)[0][0], loaded[..., order])
                savemat(folder / "a.mat", {"csi_data": loaded.numpy()})
                self.assertTrue(torch.equal(simulated_csi_dataset(root, "train", layout)[0][0], loaded))
                with self.assertRaisesRegex(ValueError, "8x4 array.*4x8"):
                    simulated_csi_dataset(root, "train", rectangular_layout(4, 8, spacing))

    def test_csi_training_on_another_array(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_sim_root(root / "csi", extra_train=1, shape=(6, 2, 8))
            config = tiny_config(root / "run", rows=4, cols=2, epochs=1)
            config.dataset.source, config.dataset.csi_root = "csi", str(root / "csi")
            self.assertEqual(run(config), 0)
            full = json.loads((root / "run/metrics/val_full.jsonl").read_text())
            self.assertEqual(full["sim"]["samples"], 4)

    def test_irregular_arrays_need_their_own_order(self):
        with tempfile.TemporaryDirectory() as root:
            layout = [(0, 0, 0), (0.5, 0, 0), (0.1, 0.4, 0)]
            savemat(Path(root) / "a.mat", {"csi": np.ones((4, 2, 3), complex)})
            with self.assertRaisesRegex(ValueError, "csi_data"):
                simulated_csi_dataset(root, "train", layout)
            savemat(Path(root) / "a.mat", {"csi_data": np.ones((4, 2, 3), complex)})
            self.assertEqual(tuple(simulated_csi_dataset(root, "train", layout)[0][0].shape), (4, 2, 3))

    def test_csi_needs_a_dataset_and_its_array(self):
        with tempfile.TemporaryDirectory() as root:
            write_sim_root(root)
            with self.assertRaisesRegex(ValueError, "BF_CSI_ROOT"):
                Trainer(csi_config(Path(root) / "run", ""))
            other = tiny_config(Path(root) / "run")
            other.dataset.source, other.dataset.csi_root = "csi", root
            with self.assertRaisesRegex(ValueError, "has 4 antennas"):
                Trainer(other)

    def test_command_line_selects_source_and_paths(self):
        def config():
            c = tiny_config("saved_models/{data}/co_train")
            c.estimator.estimator_pretrained_model = "saved_models/{data}/pre_train/estimator_epoch_final.pth"
            return c
        with mock.patch.dict(os.environ, {"BF_CSI_ROOT": "/from-env"}):
            otf = select_data_source(config())
            self.assertEqual((otf.dataset.source, otf.dataset.csi_root), ("otf", None))
            self.assertEqual(otf.training.model_save_path, "saved_models/otf/co_train")
            csi = select_data_source(config(), "csi")
            self.assertEqual((csi.dataset.source, csi.dataset.csi_root), ("csi", "/from-env"))
            self.assertEqual(csi.estimator.estimator_pretrained_model,
                             "saved_models/csi/pre_train/estimator_epoch_final.pth")
            self.assertEqual(select_data_source(config(), "csi", "/from-cli").dataset.csi_root, "/from-cli")
        with self.assertRaisesRegex(ValueError, "--data csi"):
            select_data_source(config(), "otf", "/from-cli")

    def test_array_file_sets_the_platform(self):
        array = SimpleNamespace(bs_array_layout_wavelength=rectangular_layout(4, 4, 0.76), num_subcarriers=8,
                                max_theta=40, num_beams=16)
        self.assertEqual(assumption.from_array(array).sample_num, 16)
        config = tiny_config("unused")
        config.dataset = dataset.otf_array(array)
        dp = load_data_process(config, "cpu")
        self.assertEqual((dp.num_antennas, dp.antenna_info.max_theta), (16, 40))
        self.assertLess(dp.otf_generator.sample_paths(500).theta_rad.max().item(), np.deg2rad(40))

    def test_missing_stage1_weights_are_named(self):
        with tempfile.TemporaryDirectory() as root:
            config = tiny_config(Path(root) / "run")
            config.estimator.estimator_pretrained_model = f"{root}/pre/estimator_epoch_final.pth"
            with self.assertRaisesRegex(FileNotFoundError, "train stage 1"):
                run(config)

    def test_mixing_sources_must_be_explicit(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_sim_root(root / "csi")
            self.assertEqual(run(tiny_config(root / "pre", rows=16, cols=16, scheme="pre-defined", epochs=1)), 0)
            weights = str(root / "pre/estimator_epoch_final.pth")
            config = csi_config(root / "co", root / "csi", epochs=1)
            config.estimator.estimator_pretrained_model = weights
            with self.assertRaisesRegex(ValueError, "trained with --data otf"):
                select_data_source(config, "csi")
            self.assertEqual(run(select_data_source(config, "csi", estimator=weights)), 0)

            arn = csi_config("unused", root / "csi")
            del arn.estimator
            arn.arn_model = ARN_model.typical_ARN()
            arn = ARN_training.add_train_ARN(arn, config_name="tiny")
            arn.training.batch_size, arn.training.epochs, arn.training.num_workers = 1, 1, 0
            arn.training.model_save_path = str(root / "arn/{data}")
            arn.generator.generator_pretrained_model = str(root / "co/generator_epoch_final.pth")
            ARNTrainer(select_data_source(arn, "csi")).train()
            self.assertTrue((root / "arn/csi/model_epoch_final.pth").exists())


if __name__ == "__main__":
    unittest.main()
