import torch
import torch.nn as nn
from .utils import antenna_info, get_uniform_samples
import numpy as np


def transform_weights(B):
    """Complex antenna weights from raw values in [-1, 1]: phase 2*pi*B, antenna off where B < 0."""

    if not torch.all((B >= -1) & (B <= 1)):
        raise ValueError("All elements in B must be in the range [-1, 1].")

    active_antenna = (B >= 0) 
    weights_output = torch.zeros_like(B, dtype= torch.complex64)
    weights_output[active_antenna] = torch.exp(2 * torch.pi * 1j * B[active_antenna])
    
    return weights_output,active_antenna
    

class ParametricGenerator(nn.Module):
    """Learned measurement beams.

    With ``phase_only`` every antenna stays on and only its phase is learned: parameters -1 to 1 are
    phases -pi to pi, and values beyond wrap around. Otherwise a negative
    parameter switches its antenna off, as in the published models. The mode is saved with the
    weights; weights without it come from the switching generator and are loaded as such.
    """

    def __init__(self, channel_number, num_antennas, initial_value=None, phase_only=True):
        super().__init__()
        self.phase_only = phase_only
        self.channel_number = channel_number
        self.num_antennas = num_antennas
        self.input_dim = channel_number * num_antennas

        if initial_value is None:
            self.weights = nn.Parameter(torch.empty(1, self.input_dim))
            nn.init.uniform_(self.weights, -1, 1)
        else:
            # 加载 numpy 文件
            init_array = np.load(initial_value)  # e.g., "uniform_4x4_hidden_variable.npy"
            init_tensor = torch.from_numpy(init_array).float()

            # 确保尺寸匹配
            assert init_tensor.numel() == self.input_dim, \
                f"Loaded tensor has {init_tensor.numel()} elements, expected {self.input_dim}"

            # reshape 并注册为可训练参数
            self.weights = nn.Parameter(init_tensor.view(1, self.input_dim))
    
    def forward(self, z=None):
        batch_size = z.size(0) if z is not None else 1
        x = self.weights.repeat(batch_size, 1)  # 保持 batch 维度
        if self.phase_only:
            # Phase pi * x. transform_weights expects it in turns from 0 to 1, where no antenna is off.
            x = torch.remainder(x / 2, 1.0)
        else:
            x = torch.tanh(x) # necessary
        x = x.view(batch_size, self.channel_number, self.num_antennas)
        return x

    def get_extra_state(self):
        return torch.tensor(self.phase_only)

    def set_extra_state(self, state):
        self.phase_only = bool(state)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        # Copy: the caller's dict must not gain a key.
        state_dict = {prefix + "_extra_state": torch.tensor(False), **state_dict}
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def generate(self, z=None):
        raw_weights = self.forward(z)
        weight, active_antenna = transform_weights(raw_weights)
        return weight, active_antenna



    
class PredefinedGenerator():
    def __init__(self, sample_mode, sample_num, array_layout_wavelength, angle_steps_theta, angle_steps_phi, max_theta, device):
        self.antenna_info = antenna_info(
            layout_wavelength=array_layout_wavelength,
            max_theta=max_theta,
        )
        self.num_antennas = self.antenna_info.num_antennas
        self.sample_mode = sample_mode
        self.sample_num = sample_num
        self.angle_steps_theta = angle_steps_theta
        self.angle_steps_phi = angle_steps_phi
        self.device = device

    def _generate_query_weights(self):
        # return [antennas, phi_steps*theta_steps]
        weights = self.antenna_info.generate_angles(self.angle_steps_theta,self.angle_steps_phi)
        weights = torch.from_numpy(weights)
        return weights.reshape(
            self.num_antennas, self.angle_steps_theta * self.angle_steps_phi
        )
    
    def _generate_small_shape(self):
        # return [antennas, sample_num]
        if self.sample_mode == "random":
            random_phase = 2 * torch.pi * torch.rand(self.num_antennas, self.sample_num)
            weights = torch.exp(1j * random_phase)
        elif self.sample_mode == "uniform" or self.sample_mode == "fixed" :
            sample_points = get_uniform_samples(self.sample_num, self.antenna_info.max_theta)
            weights = torch.zeros(self.num_antennas, self.sample_num, dtype=torch.complex64)
            for i, (phi, theta) in enumerate(sample_points):
                weight_for_angle = self.antenna_info.generate_toward_angles([theta], [phi])
                weights[:, i] = torch.from_numpy(weight_for_angle).reshape(self.num_antennas)
        else:
            raise ValueError("Not valid sample_mode")
        return weights / torch.abs(weights)
    
    
    def generate(self, batch_size = 1):
        weights = self._generate_small_shape().T.unsqueeze(0).expand(batch_size, -1, -1)
        active_antenna = (abs(weights) > 0).float()
        return weights.to(self.device), active_antenna.to(self.device)

    def generate_weights_toward_angles(self, phi_theta_turple, one_direction_only = False):
        # return [1, sample_num, antennas]
        if one_direction_only:
            phi_theta_turple = [phi_theta_turple]
        else:
            if len(phi_theta_turple) != self.sample_num:
                raise ValueError(f"the length of phi_theta_turple should be {self.sample_num}, but got {len(phi_theta_turple)}")
        weights_out = torch.zeros(
            self.num_antennas, len(phi_theta_turple), dtype=torch.complex64
        )
        for i in range(len(phi_theta_turple)):
            phi, theta = phi_theta_turple[i]
            weights = self.antenna_info.generate_toward_angles(thetas=[theta], phis=[phi])
            weights = torch.from_numpy(weights)
            weights_out[:, i] = weights.reshape(self.num_antennas)

        return weights_out.T.unsqueeze(0).to(self.device)
        


def load_predefined_generator(config, device):
    ds = config.dataset
    dg = config.generator
    return PredefinedGenerator(
        sample_mode = dg.type,
        sample_num = config.assumption.sample_num,
        array_layout_wavelength=ds.bs_array_layout_wavelength,
        angle_steps_theta = config.assumption.angle_steps_theta,
        angle_steps_phi = config.assumption.angle_steps_phi,
        max_theta = ds.max_theta,
        device=device,
    )
