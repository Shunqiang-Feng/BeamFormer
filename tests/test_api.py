import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from beamformer import BeamFormer
from beamformer.modules import AmplitudeRecoveryNetwork
from beamformer.train import Trainer
from tests.test_training import tiny_config


class BeamFormerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.run_dir = Path(cls.folder.name) / "co_train"
        config = tiny_config(cls.run_dir, rows=2, cols=3, epochs=1)
        config.dataset.max_theta = 60
        cls.trainer = Trainer(config)
        cls.trainer.train()
        torch.manual_seed(0)
        cls.arn = AmplitudeRecoveryNetwork(4, 512)
        torch.nn.init.constant_(cls.arn.head.bias, 0.5)
        cls.arn_file = Path(cls.folder.name) / "arn.pth"
        torch.save(cls.arn.state_dict(), cls.arn_file)
        cls.model = BeamFormer.from_pretrained(cls.run_dir, device="cpu")

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def scenes(self, count):
        """RSS of the model's own beams, and the training code's prediction for it."""
        trainer = self.trainer
        trainer.estimator.amp_dtype = None  # inference is float32
        with torch.no_grad():
            weights = trainer._beam_weights(trainer.generator, count)
            sample, query = trainer.dp.generate_otf_rss(weights)
            trainer.estimator.eval()
            _, _, expected = trainer._spectrum_loss(weights, sample.clone(), query, trainer.estimator)
        return weights, sample.cpu().double().numpy(), expected.float().cpu().numpy()

    def test_settings_come_from_the_run_record(self):
        self.assertEqual((self.model.array.shape, self.model.num_beams), ((6, 3), 4))
        self.assertEqual((self.model.thetas[-1], len(self.model.phis)), (60, 4))

    def test_beams_are_the_trained_ones_with_unit_power(self):
        weights = self.scenes(1)[0][0].cpu().numpy()
        beams = self.model.beams()
        np.testing.assert_allclose(np.linalg.norm(beams, axis=1), 1, rtol=1e-5)
        np.testing.assert_allclose(beams, weights / np.linalg.norm(weights, axis=1, keepdims=True), atol=1e-6)

    def test_prediction_matches_the_training_code(self):
        _, rss, expected = self.scenes(5)
        result = self.model.predict(rss)
        np.testing.assert_allclose(result.spectrum.reshape(5, -1), expected, atol=1e-4)
        for i in range(5):
            one = self.model.predict(rss[i])
            np.testing.assert_allclose(one.spectrum, result.spectrum[i], atol=1e-4)
            self.assertEqual(one.best_weights.shape, (6,))

    def test_direction_and_weights_belong_together(self):
        result = self.model.predict(self.scenes(5)[1])
        theta, phi = np.radians(result.best_direction)
        direction = np.stack([np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)], axis=1)
        channel = np.exp(2j * np.pi * direction @ self.model.array.T)  # a path arriving from there
        gain = np.abs((channel * result.best_weights).sum(axis=1)) ** 2
        np.testing.assert_allclose(gain, 6, rtol=1e-4)  # full array gain

    def test_db_input_and_constant_gain_change_nothing(self):
        rss = self.scenes(3)[1]
        linear = self.model.predict(rss)
        for other in (self.model.predict(rss * 1e-9), self.model.predict(10 * np.log10(rss) - 70, db=True)):
            np.testing.assert_allclose(other.spectrum, linear.spectrum, atol=1e-4)

    def test_arn_gives_the_peak_in_the_input_unit(self):
        self.assertIsNone(self.model.predict(self.scenes(1)[1]).peak_rss)
        model = BeamFormer.from_pretrained(self.run_dir, arn=self.arn_file, device="cpu")
        rss = self.scenes(3)[1]
        sample = torch.tensor(rss / rss.max(axis=1, keepdims=True), dtype=torch.float32)
        with torch.no_grad():
            expected = rss.max(axis=1) / self.arn.eval()(sample).mean(dim=1).numpy()
        peak = model.predict(rss).peak_rss
        np.testing.assert_allclose(peak, expected, rtol=1e-4)
        np.testing.assert_allclose(model.predict(10 * np.log10(rss), db=True).peak_rss, 10 * np.log10(peak), atol=1e-3)
        self.assertEqual(np.ndim(model.predict(rss[0]).peak_rss), 0)

    def test_bad_input_is_named(self):
        for rss, message in ((np.ones(5), "shape"), (np.full(4, -60.0), "db=True"), (np.zeros(4), "zero"),
                             (np.array([1, 1, 1, np.nan]), "NaN")):
            with self.assertRaisesRegex(ValueError, message):
                self.model.predict(rss)
        with self.assertRaisesRegex(FileNotFoundError, "estimator_epoch_final.pth"):
            BeamFormer.from_pretrained(self.folder.name)


if __name__ == "__main__":
    unittest.main()
