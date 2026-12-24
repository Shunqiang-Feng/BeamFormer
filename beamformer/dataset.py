import hashlib
import json
import re
from pathlib import Path, PurePosixPath
import numpy as np
import torch,os
from .utils import antenna_info, beamform_complex_single_f_4_wg, read_csi_file_to_torch, normalize_weights, weights_data_source
from torch.utils.data import Dataset
import torch
from .otf import OnTheFlyRSSGenerator

def check_tensor_dim(tensor, expect_dim):
    if tensor.dim() != expect_dim:
        raise ValueError(f"Tensor dimension is {tensor.dim()}, but expected 4.")

class data_process_4_weight_generator():
    def __init__(self, device, array_layout_wavelength,
                 angle_steps_theta, angle_steps_phi, array_factor_steps_theta, array_factor_steps_phi,
                 num_subcarriers,
                 max_theta, legacy_af_grid=False):
        # self.src_folder_path = src_folder_path
        self.angle_steps_theta = angle_steps_theta
        self.angle_steps_phi = angle_steps_phi
        self.array_factor_steps_theta = array_factor_steps_theta
        self.array_factor_steps_phi = array_factor_steps_phi
        self.num_subcarriers = num_subcarriers
        self.antenna_info = antenna_info(
            layout_wavelength=array_layout_wavelength,
            max_theta=max_theta,
        )
        self.num_antennas = self.antenna_info.num_antennas
        self.device = device
        self.otf_generator = None
        self._query_weights_cache = None
        self._query_position_encoding_cache = None
        self.legacy_af_grid = legacy_af_grid

    def set_legacy_af_grid(self, legacy_af_grid):
        """Match the array-factor grid of the estimator about to be used."""
        if legacy_af_grid != self.legacy_af_grid:
            self.legacy_af_grid = legacy_af_grid
            self._query_position_encoding_cache = None

    def _generate_act1_weights(self, K):
        weights = torch.zeros(K, 1, dtype=torch.complex64, device=self.device)
        weights[:, 0] = 1.0
        return weights
    
    def _generate_rss(self, csi_mat, weights):
        # csi_mat: [batch_size(b), freq(f), rx, tx]
        # weights: [batch_size(b), sample_num(s), t_or_r]
        # return [batch_size, sample_num]
        check_tensor_dim(csi_mat, 4)
        check_tensor_dim(weights, 3)

        batch_size = csi_mat.shape[0]
        # UE is modeled as a single active antenna. For legacy multi-Rx CSI,
        # activate only its first element.
        act1_weights = torch.zeros(
            batch_size,
            weights.shape[1],
            csi_mat.shape[2],
            dtype=weights.dtype,
            device=self.device,
        )
        act1_weights[..., 0] = 1.0
        
        act1_weights = normalize_weights(act1_weights)
        weights = normalize_weights(weights)
        return beamform_complex_single_f_4_wg(act1_weights, csi_mat, weights)
    
    def generate_sample_rss(self, csi_mat, sample_weights):
        # csi_mat: [batch_size(b), freq(f), rx, tx]
        # weights: [batch_size(b), sample_num(s), antennas]
        # ensure sample_weights share same precision with csi_mat
        sample_num = sample_weights.shape[1]
        batch_size = csi_mat.shape[0]
    
        sample_weights = sample_weights.to(dtype = csi_mat.dtype)
        rss = self._generate_rss(csi_mat, sample_weights) # rss: [batch_size, sample_num]
        return rss



    def generate_max_rss(self, csi_mat, return_direction=False):
        batch_size = csi_mat.shape[0]
        query_num = self.antenna_info.max_theta * 360
        theta_steps = self.antenna_info.max_theta  # 例如 90
        phi_steps = 360
        weights = self.antenna_info.generate_angles(self.antenna_info.max_theta, 360)
        weights = torch.from_numpy(weights).reshape(self.num_antennas, query_num)
        weights = weights.T.unsqueeze(0).expand(batch_size, -1, -1).to(self.device, csi_mat.dtype)
        
        rss = self._generate_rss(csi_mat, weights)  # return [batch_size, query_num]
        
        max_rss, max_indices = rss.max(dim=1)
        
        if not return_direction:
            return max_rss
        
        theta_indices = max_indices % theta_steps  
        phi_indices = max_indices // theta_steps   
        
        phi_degrees = phi_indices.float() * (360.0 / phi_steps) 
        # generate_angles includes both endpoints of the theta interval.
        theta_degrees = theta_indices.float() * (self.antenna_info.max_theta / (theta_steps - 1))
        
        angle_spectrum = rss.view(batch_size, phi_steps, theta_steps)
        
        return max_rss, phi_degrees, theta_degrees, angle_spectrum

    def generate_query_weights(self, batch_size):
        # target: [batch_size, query_num, antennas]
        if self._query_weights_cache is None:
            weights = self.antenna_info.generate_angles(
                self.angle_steps_theta, self.angle_steps_phi
            )
            weights = torch.from_numpy(weights).reshape(
                self.num_antennas,
                self.angle_steps_theta * self.angle_steps_phi,
            )
            self._query_weights_cache = (
                weights.T
                .unsqueeze(0)
                .to(device=self.device, dtype=torch.complex64)
            )
        return self._query_weights_cache.expand(batch_size, -1, -1)
    
    def generate_query_rss(self, csi_mat):
        batch_size = csi_mat.shape[0]
        query_num = self.angle_steps_theta*self.angle_steps_phi # 1600
        query_weights = self.generate_query_weights(batch_size).to(csi_mat.dtype)
        # print(f"CSI_MAT dtype: {csi_mat.dtype}, query_weights dtype: {query_weights.dtype}")
        return self._generate_rss(csi_mat, query_weights)

    def enable_otf(self, otf_config):
        self.otf_generator = OnTheFlyRSSGenerator(
            array_layout_wavelength=self.antenna_info.layout_wavelength,
            num_subcarriers=self.num_subcarriers,
            max_theta_deg=self.antenna_info.max_theta,
            min_paths=otf_config.min_paths,
            max_paths=otf_config.max_paths,
            amplitude_floor_db=otf_config.amplitude_floor_db,
            spread_bins_min=otf_config.spread_bins_min,
            spread_bins_max=otf_config.spread_bins_max,
            device=self.device,
        )

    def generate_otf_rss(self, sample_weights, paths=None):
        """RSS for freshly sampled scenes, or for given ``paths`` (validation)."""
        if self.otf_generator is None:
            raise RuntimeError("OTF RSS generation is not enabled")
        if paths is None:
            paths = self.otf_generator.sample_paths(sample_weights.shape[0])
        # The dense query codebook is fixed and the synthesizer broadcasts it.
        query_weights = self.generate_query_weights(1)
        return self.otf_generator.sample_and_query_rss(
            paths, sample_weights, query_weights
        )
    
    def generate_sample_position_encoding(self, sample_weights):
        """Generate array-factor position encoding for samples. Returns [batch_size, sample_num, enc_dim]."""
        batch_size, sample_num, num_antennas = sample_weights.shape
        if num_antennas != self.num_antennas:
            raise ValueError("sample weight size does not match the BS array layout")
        sample_weights_reshaped = sample_weights.reshape(
            batch_size * sample_num, num_antennas
        ).T
        AF_magnitude, _ = self.antenna_info.get_af_vector(
            weights=sample_weights_reshaped,
            theta_steps=self.array_factor_steps_theta,
            phi_steps=self.array_factor_steps_phi,
            device=self.device,
            legacy_grid=self.legacy_af_grid)
        AF_magnitude = AF_magnitude.reshape(batch_size, sample_num, -1)
        return AF_magnitude.to(device=self.device, dtype=torch.float32)

    def generate_query_position_encoding(self, batch_size):
        """Generate array-factor position encoding for query points. Returns [batch_size, query_num, enc_dim]."""
        if self._query_position_encoding_cache is None:
            query_num = self.angle_steps_theta * self.angle_steps_phi
            query_weights = self.generate_query_weights(batch_size=1)
            query_weights = query_weights[0].T
            AF_magnitude, _ = self.antenna_info.get_af_vector(
                weights=query_weights,
                theta_steps=self.array_factor_steps_theta,
                phi_steps=self.array_factor_steps_phi,
                device=self.device,
                legacy_grid=self.legacy_af_grid,
            )
            self._query_position_encoding_cache = AF_magnitude.reshape(
                1, query_num, -1
            ).to(self.device)
        return self._query_position_encoding_cache.expand(batch_size, -1, -1)


class simulated_csi_dataset(Dataset):
    """One split of the simulated (ray-traced) CSI, for training or validation.

    ``root`` is either a processed BeamFormer-Dataset root (``shards/*/samples.jsonl``,
    only verified shards, filtered by ``split``) or a directory of ``.mat`` files, which
    has no splits and is used whole.
    Samples are ordered by ID so the set does not depend on the file system.
    ``layout_wavelength`` is the BS array of the CSI (default: 16x16).
    """

    def __init__(self, root, split, layout_wavelength=None):
        root = Path(root)
        records = []
        if (root / "shards").is_dir():
            for shard in sorted((root / "shards").glob("shard-*")):
                if not any((shard / m).exists() for m in ("EXTRACTED.json", "READY.json")):
                    continue
                with (shard / "samples.jsonl").open() as stream:
                    for line in stream:
                        record = json.loads(line)
                        if record["split"] != split:
                            continue
                        relative = PurePosixPath(record["csi_file"])
                        if relative.is_absolute() or ".." in relative.parts:
                            raise ValueError("Unsafe CSI path in manifest")
                        records.append((record["sample_id"], str(shard / relative)))
        elif root.is_dir():
            records = [(str(path.relative_to(root)), str(path)) for path in root.rglob("*.mat")]
        if not records:
            raise ValueError(f"No simulated {split} samples under {root}")
        records.sort()
        if len({sample_id for sample_id, _ in records}) != len(records):
            raise ValueError(f"Duplicate sample IDs in simulated {split} data")
        self.records = records
        self.layout_wavelength = layout_wavelength
        self._check_array()
        self.fingerprint = hashlib.sha256(
            "\n".join(sample_id for sample_id, _ in records).encode()
        ).hexdigest()

    def _check_array(self):
        self[0]  # fails here, not in a loader process, if the antennas do not match
        if self.layout_wavelength is None:
            return
        # The number of antennas cannot tell 8x32 from 16x16; BeamFormer-Dataset names its folders t<M>x<N>_r...
        layout = np.round(np.asarray(self.layout_wavelength, dtype=np.float64), 6)
        shape = (len(np.unique(layout[:, 1])), len(np.unique(layout[:, 0])))
        for folder in {os.path.dirname(path) for _, path in self.records}:
            named = re.search(r"(?:^|/)t(\d+)x(\d+)_r\d+x\d+", folder)
            if named and tuple(map(int, named.groups())) != shape:
                raise ValueError(f"{folder} holds CSI of a {named[1]}x{named[2]} array, but configs/array.py "
                                 f"describes {shape[0]}x{shape[1]} (rows x columns)")

    def __getitem__(self, idx):
        return read_csi_file_to_torch(self.records[idx][1], self.layout_wavelength), idx

    def __len__(self):
        return len(self.records)


class on_the_fly_dataset(Dataset):
    """A virtual finite epoch; samples are synthesized later on the GPU."""

    def __init__(self, samples_per_epoch):
        if samples_per_epoch < 1:
            raise ValueError("samples_per_epoch must be positive")
        self.samples_per_epoch = samples_per_epoch

    def __getitem__(self, idx):
        return idx

    def __len__(self):
        return self.samples_per_epoch
    

def csi_batches(size, batch_size, rank, world_size, seed, epoch, start=0):
    """This rank's sample indices for each step of one epoch, from step ``start`` on.

    Every epoch is a new seeded permutation shared by all ranks; the incomplete last
    global batch is dropped. A resumed run passes the steps it already took.
    """
    order = torch.randperm(size, generator=torch.Generator().manual_seed(seed + epoch))
    steps = size // (batch_size * world_size)
    return [order[first:first + batch_size].tolist()
            for first in ((step * world_size + rank) * batch_size for step in range(start, steps))]


def load_train_csi(config):
    """Training CSI for ``dataset.source == "csi"``; None when scenes are synthesized."""
    ds = config.dataset
    if ds.source == "otf":
        if ds.add_noise:
            raise ValueError("dataset.add_noise applies to CSI training only")
        return None
    if ds.source != "csi":
        raise ValueError(f"Unknown data source: {ds.source}")
    if not ds.csi_root:
        raise ValueError("CSI training needs a dataset: pass --csi-root or set BF_CSI_ROOT")
    data = simulated_csi_dataset(ds.csi_root, "train", ds.bs_array_layout_wavelength)
    ds.samples_per_epoch = len(data)
    return data


def add_data_arguments(parser):
    parser.add_argument("--data", choices=("otf", "csi"),
                        help="training data: scenes synthesized on the fly, or simulated CSI files "
                             "(default: dataset.source of the config)")
    parser.add_argument("--csi-root", help="CSI dataset for --data csi (default: $BF_CSI_ROOT)")


def select_data_source(config, data=None, csi_root=None, estimator=None, generator=None):
    """Apply the command line's data choice to a config.

    Fills the ``{data}`` placeholder of the config's paths. Weights of the previous stage
    must come from the same data source unless they are named explicitly.
    """
    ds = config.dataset
    ds.source = data or ds.source
    if ds.source == "csi":
        ds.csi_root = csi_root or os.environ.get("BF_CSI_ROOT") or ds.csi_root
    elif csi_root:
        raise ValueError("--csi-root needs --data csi")
    config.training.model_save_path = config.training.model_save_path.replace("{data}", ds.source)
    for section, field, explicit in (("estimator", "estimator_pretrained_model", estimator),
                                     ("generator", "generator_pretrained_model", generator)):
        settings = getattr(config, section, None)
        if explicit:
            if not hasattr(settings, field):
                raise ValueError(f"this stage loads no pretrained {section}")
            setattr(settings, field, explicit)
        elif getattr(settings, field, None):
            path = getattr(settings, field).replace("{data}", ds.source)
            setattr(settings, field, path)
            source = weights_data_source(path)
            if source not in (None, ds.source):
                raise ValueError(f"{path} was trained with --data {source}, this run uses {ds.source}; "
                                 f"pass --pretrained-{section} to combine them on purpose")
    return config


def load_data_process(config, device):
    dp = data_process_4_weight_generator(
        device=device,
        array_layout_wavelength=config.dataset.bs_array_layout_wavelength,
        angle_steps_theta = config.assumption.angle_steps_theta,
        angle_steps_phi = config.assumption.angle_steps_phi,
        array_factor_steps_theta = config.assumption.array_factor_steps_theta,
        array_factor_steps_phi = config.assumption.array_factor_steps_phi,
        num_subcarriers = config.dataset.num_subcarriers,
        max_theta = config.dataset.max_theta,
        legacy_af_grid = getattr(config.assumption, "legacy_af_grid", False),
    )
    dp.enable_otf(config.dataset.otf)  # CSI-trained models are validated on OTF scenes too
    return dp
