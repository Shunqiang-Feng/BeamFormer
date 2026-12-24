"""Use a trained BeamFormer: which beams to measure, and the best direction from their RSS."""

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from .dataset import data_process_4_weight_generator
from .modules import AmplitudeRecoveryNetwork, FastTransformerModel
from .utils import normalize_weights, training_record, uses_legacy_af_grid
from .weight_generator import ParametricGenerator, transform_weights

# File names written by the trainers, then those of the published models.
ESTIMATOR_FILES = ("estimator_epoch_final.pth", "estimator.pth")
GENERATOR_FILES = ("generator_epoch_final.pth", "generator.pth")
ARN_FILES = ("model_epoch_final.pth", "arn_model.pth")


@dataclass
class BeamPrediction:
    """Result for one RSS vector; every field gains a leading batch axis for batched input."""
    theta: np.ndarray         # best direction: angle from broadside, degrees
    phi: np.ndarray           # best direction: azimuth, degrees
    best_weights: np.ndarray  # [antennas] unit-power weights of the beam in that direction
    spectrum: np.ndarray      # [phi, theta] predicted RSS of every direction, scaled to 0..1
    peak_rss: np.ndarray      # RSS expected in the best direction, in the unit of the input; None without an ARN

    @property
    def best_direction(self):
        return self.theta, self.phi


class BeamFormer:
    """A trained model. ``from_pretrained`` builds it; see docs/inference.md for the conventions.

    Attributes: ``array`` ([antennas, 3] in wavelengths), ``num_beams``, and ``thetas`` and
    ``phis``, the directions of the spectrum in degrees.
    """

    def __init__(self, settings, estimator_state, generator_state, arn_state=None, legacy_af_grid=False, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        spec, scene = settings.assumption, settings.dataset
        self.array = np.asarray(scene.bs_array_layout_wavelength, dtype=np.float64)
        self.num_beams = spec.sample_num
        self._grid = (spec.angle_steps_phi, spec.angle_steps_theta)
        self.phis = np.linspace(0, 360, spec.angle_steps_phi, endpoint=False)
        self.thetas = np.linspace(0, scene.max_theta, spec.angle_steps_theta)

        generator = ParametricGenerator(self.num_beams, len(self.array))
        generator.load_state_dict(generator_state)
        self._estimator = FastTransformerModel(settings.estimator)
        self._estimator.load_state_dict(estimator_state)
        self._estimator.to(self.device).eval()
        self._arn = None
        if arn_state is not None:
            self._arn = AmplitudeRecoveryNetwork(self.num_beams, arn_state["pos_embed"].shape[-1])
            self._arn.load_state_dict(arn_state)
            self._arn.to(self.device).eval()

        geometry = data_process_4_weight_generator(
            self.device, self.array, spec.angle_steps_theta, spec.angle_steps_phi,
            spec.array_factor_steps_theta, spec.array_factor_steps_phi,
            num_subcarriers=None, max_theta=scene.max_theta, legacy_af_grid=legacy_af_grid)
        with torch.no_grad():
            beams = transform_weights(generator())[0].to(self.device)
            self._beams = normalize_weights(beams)[0].cpu().numpy()
            self._directions = normalize_weights(geometry.generate_query_weights(1))[0].cpu().numpy()
            # Beams and directions are fixed, so their patterns are encoded only once.
            self._beam_encoding, self._direction_encoding = self._estimator.prepare_positional_encoding(
                geometry.generate_sample_position_encoding(beams), geometry.generate_query_position_encoding(1))

    @classmethod
    def from_pretrained(cls, folder, arn=None, device=None):
        """Load a stage-2 run directory, e.g. ``saved_models/otf/co_train``.

        The array and model size come from its ``run_config.json``. Weights without that file are
        taken for the published models: 16x16 half-wavelength array, 64 beams.
        ``arn`` is the stage-3 directory or weight file; by default it is looked for in ``folder``.
        """
        folder = Path(folder)
        estimator_path = _find(folder, ESTIMATOR_FILES)
        generator_path = _find(folder, GENERATOR_FILES)
        if arn is None:
            arn_path = _find(folder, ARN_FILES, required=False)
        else:
            arn_path = Path(arn) if Path(arn).is_file() else _find(Path(arn), ARN_FILES)
        record = training_record(estimator_path)
        if record is None:
            from configs import submodules
            settings = SimpleNamespace(assumption=submodules.assumption.beam64(),
                                       dataset=submodules.dataset.homeoffice_communication_28g(),
                                       estimator=submodules.estimator.PerceiverIO())
        else:
            settings = SimpleNamespace(**{name: SimpleNamespace(**record[name])
                                          for name in ("assumption", "dataset", "estimator")})
        return cls(settings, _load(estimator_path), _load(generator_path), arn_path and _load(arn_path),
                   legacy_af_grid=uses_legacy_af_grid(estimator_path), device=device)

    def beams(self):
        """Weights of the beams to measure, complex [num_beams, antennas], each with unit total power."""
        return self._beams.copy()

    @torch.no_grad()
    def predict(self, rss, db=False):
        """Best direction from the measured RSS of ``beams()``, in the same order.

        ``rss`` is [num_beams] or [batch, num_beams], in linear power, or in dB/dBm with ``db=True``.
        Only ratios within a vector matter, so any constant gain may be left in.
        """
        rss = np.asarray(rss, dtype=np.float64)
        if rss.ndim not in (1, 2) or rss.shape[-1] != self.num_beams or not rss.size:
            raise ValueError(f"rss must have shape [{self.num_beams}] or [batch, {self.num_beams}], got {rss.shape}")
        if not np.isfinite(rss).all():
            raise ValueError("rss contains NaN or infinite values")
        single, rss = rss.ndim == 1, np.atleast_2d(rss)
        scale = rss.max(axis=1)
        if db:
            normalized = 10 ** ((rss - scale[:, None]) / 10)
        else:
            if (rss < 0).any():
                raise ValueError("linear RSS cannot be negative; pass db=True for values in dB or dBm")
            if (scale == 0).any():
                raise ValueError("every beam of an rss vector is zero")
            normalized = rss / scale[:, None]
        sample = torch.as_tensor(normalized, dtype=torch.float32, device=self.device)

        spectrum, _ = self._estimator(sample, self._beam_encoding,
                                      self._direction_encoding.expand(len(sample), -1, -1))
        best = spectrum.argmax(dim=1).cpu().numpy()
        phi_index, theta_index = np.unravel_index(best, self._grid)
        peak = None
        if self._arn is not None:
            # The ARN predicts (strongest measured beam) / (strongest direction), once per beam.
            ratio = self._arn(sample).reshape(len(sample), -1).mean(dim=1).cpu().numpy().astype(np.float64)
            ratio = np.maximum(ratio, 1e-8)
            peak = scale - 10 * np.log10(ratio) if db else scale / ratio
        result = BeamPrediction(theta=self.thetas[theta_index], phi=self.phis[phi_index],
                                best_weights=self._directions[best],
                                spectrum=spectrum.reshape(-1, *self._grid).cpu().numpy(), peak_rss=peak)
        if single:
            for name, value in vars(result).items():
                setattr(result, name, None if value is None else value[0])
        return result


def _find(folder, names, required=True):
    for name in names:
        if (folder / name).is_file():
            return folder / name
    if required:
        raise FileNotFoundError(f"{folder} has none of {', '.join(names)}")
    return None


def _load(path):
    return torch.load(path, map_location="cpu", weights_only=True)
