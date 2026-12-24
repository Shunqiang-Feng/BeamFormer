"""On-the-fly multipath sampling and direct RSS synthesis for training."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .utils import normalize_weights


@dataclass(frozen=True)
class OTFPathBatch:
    """A padded batch of independent propagation paths.

    Path lengths are in range bins, ``c / bandwidth``: paths within one bin add coherently
    over the band. No carrier, bandwidth or distance in metres is assumed.
    """

    complex_amp: torch.Tensor
    range_bins: torch.Tensor
    theta_rad: torch.Tensor
    phi_rad: torch.Tensor
    path_mask: torch.Tensor

    def subset(self, index) -> "OTFPathBatch":
        """Select scenes along the batch dimension."""
        return OTFPathBatch(
            complex_amp=self.complex_amp[index],
            range_bins=self.range_bins[index],
            theta_rad=self.theta_rad[index],
            phi_rad=self.phi_rad[index],
            path_mask=self.path_mask[index],
        )


class OnTheFlyRSSGenerator:
    """Sample multipath scenes and synthesize RSS without building full CSI.

    RSS is evaluated from the path-to-path subcarrier correlation matrix.  The
    largest intermediate therefore scales with ``beams * paths`` rather than
    ``beams * subcarriers * antennas``.
    """

    def __init__(
        self,
        *,
        array_layout_wavelength,
        num_subcarriers: int,
        max_theta_deg: float,
        min_paths: int = 1,
        max_paths: int = 25,
        amplitude_floor_db: float = -50.0,
        spread_bins_min: float = 0.03,
        spread_bins_max: float | None = None,
        device: torch.device | str = "cpu",
    ):
        if min_paths < 1 or max_paths < min_paths:
            raise ValueError("OTF path count must satisfy 1 <= min_paths <= max_paths")
        if num_subcarriers < 1:
            raise ValueError("num_subcarriers must be positive")
        if amplitude_floor_db >= 0:
            raise ValueError("amplitude_floor_db must be negative")
        # OFDM measurements repeat every num_subcarriers range bins.
        if spread_bins_max is None:
            spread_bins_max = num_subcarriers
        if not 0 < spread_bins_min <= spread_bins_max <= num_subcarriers:
            raise ValueError("path-length spread must satisfy 0 < min <= max <= num_subcarriers range bins")
        if not 0 < max_theta_deg <= 180:
            raise ValueError("max_theta_deg must be in (0, 180]")

        layout = torch.as_tensor(
            array_layout_wavelength, device=device, dtype=torch.float32
        )
        if layout.ndim != 2 or layout.shape[1] != 3 or layout.shape[0] < 1:
            raise ValueError("array_layout_wavelength must have shape [antennas, 3]")
        self.array_layout_wavelength = layout
        self.num_antennas = layout.shape[0]
        self.num_subcarriers = num_subcarriers
        self.max_theta_rad = math.radians(max_theta_deg)
        self.min_paths = min_paths
        self.max_paths = max_paths
        self.amplitude_floor_db = amplitude_floor_db
        self.spread_bins_min = spread_bins_min
        self.spread_bins_max = spread_bins_max
        self.device = torch.device(device)
        self.subcarrier_index = torch.arange(
            num_subcarriers, device=self.device, dtype=torch.float32
        )

    def sample_paths(
        self, batch_size: int, generator: torch.Generator | None = None
    ) -> OTFPathBatch:
        """Sample ``min_paths`` to ``max_paths`` independent paths per scene.

        Without ``generator`` the scenes are drawn on the training device from
        its default RNG. A seeded ``generator`` draws them on that generator's
        device, so a fixed validation set does not depend on the GPU model.
        """
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        device = self.device if generator is None else generator.device
        shape = (batch_size, self.max_paths)

        def uniform(size):
            return torch.rand(size, device=device, generator=generator)

        counts = torch.randint(
            self.min_paths,
            self.max_paths + 1,
            (batch_size,),
            device=device,
            generator=generator,
        )
        path_index = torch.arange(self.max_paths, device=device)[None, :]
        path_mask = path_index < counts[:, None]

        attenuation_db = -uniform(shape) * abs(self.amplitude_floor_db)
        amplitude = torch.pow(10.0, attenuation_db / 20.0)
        phase = 2.0 * math.pi * uniform(shape)
        complex_amp = torch.polar(amplitude, phase) * path_mask

        # Each scene draws a path-length spread log-uniformly (equal weight per
        # decade, from fully coherent to resolvable paths), then its paths'
        # lengths uniformly within it. RSS only depends on length differences.
        log_min = math.log(self.spread_bins_min)
        log_max = math.log(self.spread_bins_max)
        spread = torch.exp(log_min + (log_max - log_min) * uniform((batch_size, 1)))
        range_bins = uniform(shape) * spread
        theta_rad = self.max_theta_rad * uniform(shape)
        phi_rad = 2.0 * math.pi * uniform(shape)
        zeros = torch.zeros((), device=device)

        paths = OTFPathBatch(
            complex_amp=complex_amp,
            range_bins=torch.where(path_mask, range_bins, zeros),
            theta_rad=torch.where(path_mask, theta_rad, zeros),
            phi_rad=torch.where(path_mask, phi_rad, zeros),
            path_mask=path_mask,
        )
        if device == self.device:
            return paths
        return OTFPathBatch(
            **{
                name: getattr(paths, name).to(self.device)
                for name in OTFPathBatch.__dataclass_fields__
            }
        )

    @staticmethod
    def span_bins(paths: OTFPathBatch) -> torch.Tensor:
        """Longest minus shortest active path length of each scene, in range bins."""
        length, inactive = paths.range_bins, ~paths.path_mask
        return length.masked_fill(inactive, 0.0).amax(dim=1) - length.masked_fill(inactive, math.inf).amin(dim=1)

    def subcarrier_phase(self, paths: OTFPathBatch) -> torch.Tensor:
        """Phase factor of every path on every subcarrier, ``[B,P,F]``."""
        cycles = paths.range_bins[..., None] * self.subcarrier_index / self.num_subcarriers
        return torch.exp(-1j * 2.0 * math.pi * cycles)

    def _path_response(self, paths: OTFPathBatch) -> torch.Tensor:
        direction_x = torch.sin(paths.theta_rad) * torch.cos(paths.phi_rad)
        direction_y = torch.sin(paths.theta_rad) * torch.sin(paths.phi_rad)
        direction_z = torch.cos(paths.theta_rad)
        direction = torch.stack((direction_x, direction_y, direction_z), dim=-1)
        spatial_phase = 2.0 * math.pi * torch.einsum(
            "bpc,ac->bpa", direction, self.array_layout_wavelength
        )
        return torch.exp(1j * spatial_phase) * paths.path_mask[..., None]

    def _subcarrier_correlation(self, paths: OTFPathBatch) -> torch.Tensor:
        delay_phase = self.subcarrier_phase(paths)
        return torch.einsum(
            "bpf,bqf->bpq", delay_phase, delay_phase.conj()
        ) / self.num_subcarriers

    def rss(
        self,
        paths: OTFPathBatch,
        beam_weights: torch.Tensor,
        *,
        path_response: torch.Tensor | None = None,
        subcarrier_correlation: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return mean subcarrier RSS for weights shaped ``[B,S,M,N]``."""
        if beam_weights.ndim != 3 or beam_weights.shape[-1] != self.num_antennas:
            raise ValueError(
                f"beam_weights must have shape [B,S,{self.num_antennas}]"
            )
        batch_size = paths.complex_amp.shape[0]
        if beam_weights.shape[0] not in (1, batch_size):
            raise ValueError("beam_weights batch size must be one or match paths")

        response = self._path_response(paths) if path_response is None else path_response
        weights = normalize_weights(beam_weights).to(response.dtype)
        subcarrier_corr = (
            self._subcarrier_correlation(paths)
            if subcarrier_correlation is None
            else subcarrier_correlation
        )
        if weights.shape[0] == 1:
            beam_gain = torch.einsum("sa,bpa->bsp", weights[0], response)
        else:
            beam_gain = torch.einsum("bsa,bpa->bsp", weights, response)
        path_field = beam_gain * paths.complex_amp[:, None, :]
        power = torch.einsum(
            "bsp,bpq,bsq->bs",
            path_field,
            subcarrier_corr,
            path_field.conj(),
        ).real
        return power.clamp_min(0.0)

    def sample_and_query_rss(
        self,
        paths: OTFPathBatch,
        sample_weights: torch.Tensor,
        query_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Synthesize learned-beam and dense-query RSS while sharing path work."""
        response = self._path_response(paths)
        subcarrier_corr = self._subcarrier_correlation(paths)
        sample_rss = self.rss(
            paths,
            sample_weights,
            path_response=response,
            subcarrier_correlation=subcarrier_corr,
        )
        query_rss = self.rss(
            paths,
            query_weights,
            path_response=response,
            subcarrier_correlation=subcarrier_corr,
        )
        return sample_rss, query_rss
