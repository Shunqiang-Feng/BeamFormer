import math
import unittest
from dataclasses import replace

import torch

from beamformer.otf import OnTheFlyRSSGenerator
from beamformer.utils import antenna_info


def make_generator(**overrides):
    settings = dict(
        array_layout_wavelength=(
            (0.0, 0.0, 0.0),
            (0.5, 0.0, 0.0),
            (0.1, 0.4, 0.0),
            (0.8, 0.3, 0.1),
            (0.2, 0.9, -0.1),
        ),
        num_subcarriers=4,
        max_theta_deg=90,
        min_paths=1,
        max_paths=5,
    )
    settings.update(overrides)
    return OnTheFlyRSSGenerator(**settings)


class OnTheFlyRSSTests(unittest.TestCase):
    def test_arbitrary_array_geometry_drives_query_codebook(self):
        layout = make_generator().array_layout_wavelength.cpu().numpy()
        array = antenna_info(layout, max_theta=90)
        query_weights = array.generate_angles(theta_steps=3, phi_steps=4)
        self.assertEqual(query_weights.shape, (5, 4, 3))

        af, _ = array.get_af_vector(
            torch.from_numpy(query_weights).reshape(5, 12),
            theta_steps=2,
            phi_steps=4,
            device="cpu",
        )
        self.assertEqual(af.shape, (12, 2, 4))

    def test_array_factor_azimuth_grid(self):
        array = antenna_info(make_generator().array_layout_wavelength.numpy(), max_theta=90)
        weights = torch.polar(torch.ones(5, 1), torch.arange(5.0)[:, None])
        af, _ = array.get_af_vector(weights, theta_steps=3, phi_steps=4, device="cpu")
        theta, phi = torch.meshgrid(torch.tensor([0.0, 45.0, 90.0]).deg2rad(),
                                    torch.tensor([0.0, 90.0, 180.0, 270.0]).deg2rad(), indexing="ij")
        direction = torch.stack((theta.sin() * phi.cos(), theta.sin() * phi.sin(), theta.cos()), -1)
        phase = 2 * math.pi * direction @ make_generator().array_layout_wavelength.T
        expected = (torch.polar(torch.ones_like(phase), phase) @ weights[:, 0]).abs()
        torch.testing.assert_close(af[0], expected / expected.max(), atol=1e-5, rtol=0)
        legacy, _ = array.get_af_vector(weights, theta_steps=3, phi_steps=4, device="cpu", legacy_grid=True)
        torch.testing.assert_close(legacy[..., 0], legacy[..., -1])

    def test_sampler_obeys_path_and_delay_ranges(self):
        torch.manual_seed(7)
        generator = make_generator()
        paths = generator.sample_paths(128)
        counts = paths.path_mask.sum(dim=1)
        self.assertTrue(torch.all((counts >= 1) & (counts <= 5)))
        active = paths.path_mask
        amplitudes_db = 20.0 * torch.log10(paths.complex_amp[active].abs())
        self.assertTrue(torch.all((amplitudes_db >= -50.0) & (amplitudes_db <= 0.0)))
        self.assertTrue(torch.all(paths.theta_rad[active] < math.pi / 2))
        self.assertTrue(torch.all(paths.phi_rad[active] < 2 * math.pi))
        self.assertTrue(torch.all(paths.range_bins[active] < generator.num_subcarriers))

    def test_direct_rss_matches_explicit_subcarrier_observations(self):
        torch.manual_seed(11)
        generator = make_generator(min_paths=3, max_paths=3)
        paths = generator.sample_paths(2)
        phases = 2 * math.pi * torch.rand(2, 7, 5)
        weights = torch.exp(1j * phases).requires_grad_()

        actual = generator.rss(paths, weights)
        normalized = weights / math.sqrt(5)
        response = generator._path_response(paths)
        gain = torch.einsum("bsa,bpa->bsp", normalized, response)
        delay_phase = torch.exp(
            -2j * math.pi * paths.range_bins[..., None] * torch.arange(4.0) / 4
        )
        observations = torch.einsum(
            "bsp,bp,bpf->bsf", gain, paths.complex_amp, delay_phase
        )
        expected = observations.abs().square().mean(dim=-1)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=1e-6)

        actual.sum().backward()
        self.assertIsNotNone(weights.grad)
        self.assertTrue(torch.isfinite(weights.grad).all())

    def test_shared_query_codebook_broadcasts_over_scenes(self):
        torch.manual_seed(19)
        generator = make_generator()
        paths = generator.sample_paths(3)
        weights = torch.exp(1j * 2 * math.pi * torch.rand(1, 5, 5))
        shared = generator.rss(paths, weights)
        repeated = generator.rss(paths, weights.repeat(3, 1, 1))
        torch.testing.assert_close(shared, repeated)

    def test_log_uniform_path_length_spread(self):
        torch.manual_seed(29)
        generator = make_generator(min_paths=25, max_paths=25, num_subcarriers=128)
        paths = generator.sample_paths(20000)
        span = generator.span_bins(paths)
        self.assertTrue(torch.all(span <= 128))
        # 25 uniform lengths span ~24/26 of the scene spread; P(spread < 1.08 bins) ~ 0.43.
        within_bin = (span < 1).double().mean().item()
        self.assertGreater(within_bin, 0.38)
        self.assertLess(within_bin, 0.48)

        fixed = make_generator(spread_bins_min=0.5, spread_bins_max=0.5)
        self.assertTrue(torch.all(fixed.span_bins(fixed.sample_paths(256)) <= 0.5 + 1e-6))
        with self.assertRaises(ValueError):
            make_generator(spread_bins_min=1.0, spread_bins_max=5.0)  # beyond the 4 subcarriers
        with self.assertRaises(ValueError):
            make_generator(spread_bins_min=0.0)

    def test_paths_within_a_bin_add_coherently(self):
        # The normalized length alone decides whether two paths interfere or add in power.
        generator = make_generator(num_subcarriers=128)
        paths = generator.sample_paths(1)
        for bins, expected in ((0.001, 0.0), (1.0, 2.0), (40.0, 2.0)):
            pair = replace(paths, complex_amp=torch.tensor([[1, -1, 0, 0, 0]], dtype=torch.complex64),
                           range_bins=torch.tensor([[0.0, bins, 0, 0, 0]]), theta_rad=torch.zeros(1, 5),
                           phi_rad=torch.zeros(1, 5), path_mask=torch.tensor([[True, True, False, False, False]]))
            beam = generator._path_response(pair)[:, :1].conj()
            rss = generator.rss(pair, beam).item() / generator.num_antennas
            self.assertAlmostEqual(rss, expected, places=3)


if __name__ == "__main__":
    unittest.main()
