"""Building blocks and their defaults, shared by all configs. Most users never edit this file."""

from types import SimpleNamespace
import os
import copy


class assumption:
    @staticmethod
    def beam64(legacy_af_grid=False):
        """Reference beam sampling and beam spectrum resolution settings."""
        config = SimpleNamespace(
            sample_num=64,                   # number of reference beams swept at the base station
            angle_steps_theta=20,            # elevation bins of the output beam spectrum (θ ∈ [0°, 90°])
            angle_steps_phi=80,              # azimuth bins of the output beam spectrum (φ ∈ [0°, 360°))
            array_factor_steps_theta=16,     # elevation bins for array-factor (beam pattern) encoding
            array_factor_steps_phi=64,       # azimuth bins for array-factor encoding → 1024-dim AF vector
            legacy_af_grid=legacy_af_grid,   # True only for estimators trained before the 0°/360° duplicate was removed
        )
        config.angle_spectrum_length = config.angle_steps_theta * config.angle_steps_phi  # total query beams (1600)
        return config

    @staticmethod
    def from_array(array_config):
        """The default resolution with the number of beams set in configs/array.py."""
        config = assumption.beam64()
        config.sample_num = getattr(array_config, "num_beams", config.sample_num)
        return config


class dataset:
    @staticmethod
    def otf_array(array_config):
        """Training data for a wavelength-normalized BS array: OTF scenes or CSI files of that array."""
        layout = tuple(tuple(position) for position in array_config.bs_array_layout_wavelength)
        if not layout or any(len(position) != 3 for position in layout):
            raise ValueError("bs_array_layout_wavelength must have shape [antennas, 3]")
        ds = SimpleNamespace(
            name='otf_array',
            source="otf",            # "otf" or "csi"; --data overrides
            csi_root=None,           # CSI dataset; --csi-root, then $BF_CSI_ROOT override
            add_noise=False,         # CSI training only: add thermal noise to the training CSI
            snr_min=None,            # SNR (dB) of that noise; None = 290 K thermal noise floor
            samples_per_epoch=900_881,  # OTF epoch = training split of the simulated CSI dataset; CSI uses its own size
            bs_array_layout_wavelength=layout,
            num_antennas=len(layout),
            num_subcarriers=array_config.num_subcarriers,
            subcarrier_spacing_hz=getattr(array_config, "subcarrier_spacing_hz", None),  # optional, see configs/array.py
            max_theta=getattr(array_config, "max_theta", 90),  # maximum elevation angle of the beam spectrum
            otf=SimpleNamespace(
                min_paths=1,
                max_paths=25,
                amplitude_floor_db=-50.0,
                # Each scene's path-length spread is log-uniform in [min, max] range bins
                # (c / bandwidth): from fully coherent paths to num_subcarriers bins (max None).
                spread_bins_min=0.03,
                spread_bins_max=None,
            ),
        )
        return ds

    @staticmethod
    def homeoffice_communication_28g(add_noise=False, snr_min=None):
        """The 16x16 array of the published models, whatever configs/array.py describes."""
        from configs.array import rectangular_layout
        return dataset.otf_array(SimpleNamespace(
            bs_array_layout_wavelength=rectangular_layout(16, 16), num_subcarriers=128))


class estimator:
    @staticmethod
    def PerceiverIO(depth=8, array_factor_len=1024, dim=1024, num_latents=64, latent_dim=1024,
                    cross_heads=8, latent_heads=8, decoder_ff=True, optimizer="adamw",
                    estimator_pretrained_model=None, seq_dropout_prob=0):
        """Latent Beam Processor: Perceiver IO transformer that maps reference beam RSS to full beam spectrum."""
        config = SimpleNamespace(
            type="perceiver_io",
            depth=depth,                     # number of latent self-attention layers
            array_factor_len=array_factor_len, # input token dimension = AF encoding size (16×64=1024)
            dim=dim,                         # projection dimension of input tokens
            num_latents=num_latents,         # number of learnable latent tokens (compact channel representation)
            latent_dim=latent_dim,           # feature dimension of each latent token
            cross_heads=cross_heads,         # attention heads for cross-attention (context→latent, latent→query)
            latent_heads=latent_heads,       # attention heads for latent self-attention
            decoder_ff=decoder_ff,           # whether to add FFN after decoder cross-attention
            estimator_pretrained_model=estimator_pretrained_model,
            optimizer=optimizer,
            seq_dropout_prob=seq_dropout_prob,  # input token dropout for robustness to missing reference beams
        )
        config.dim_feedforward = config.array_factor_len * 2  # FFN hidden size (2× expansion)
        config.queries_dim = config.dim
        config.cross_dim_head = config.queries_dim // config.cross_heads
        config.latent_dim_head = config.latent_dim // config.latent_heads
        return config


class generator:
    @staticmethod
    def random():
        """Random full-array phase beams regenerated for every training batch."""
        return SimpleNamespace(
            name="random",
            type="random",
            phase_constraint=False,
        )

    @staticmethod
    def parametric_generator(generator_pretrained_model=None, phase_only=True):
        """Beam Generator: learnable module that optimizes reference beam weight vectors end-to-end."""
        return SimpleNamespace(
            name='PARAM',
            type='PARAM',
            generator_pretrained_model=generator_pretrained_model,
            phase_only=phase_only,    # learn phases with every antenna on; False also learns to switch antennas off.
                                      # Pretrained weights bring their own mode.
            phase_constraint=False,   # phase quantization constraint for hardware-limited phased arrays
        )


class training:
    @staticmethod
    def pre_defined(local_config_name):
        """Train only the estimator with freshly sampled random beams."""
        config = training.co_train(local_config_name)
        config.scheme = "pre-defined"
        config.random_seed = 10042  # distinct from stages 2 and 3
        return config

    @staticmethod
    def co_train(local_config_name):
        """Co-training config for the Beam Pattern Encoder, Latent Beam Processor, and Beam Generator."""
        return SimpleNamespace(
            batch_size=120,          # per-GPU batch size (global batch = batch_size × launched processes)
            global_batch=None,       # if set, overrides batch_size with global_batch / launched processes
            warmup_ratio=0.05,       # fraction of steps for linear LR warm-up
            learning_rate=1e-5,      # default LR (overridden per module below)
            lr_generator=1e-4,       # higher LR for the Beam Generator (trained from scratch in stage 2)
            lr_estimator=1e-5,       # LR for the Beam Pattern Encoder + Latent Beam Processor
            random_seed=42,          # plus the GPU rank; stages use distinct seeds so none replays another's scenes
            model_save_path=os.path.join("saved_models", "{data}", local_config_name),  # run directory; {data} = otf or csi
            epochs=30,               # Stage 2 joint Generator + Estimator training
            total_steps=None,        # LR-schedule length; None = epochs × samples_per_epoch / global batch
            budget_hours=None,       # stop (and finish) after this much training time; None = no limit
            precision="bf16",        # estimator trunk autocast; "fp32" for GPUs without bf16. RSS, output head and loss stay float32
            scheme='co-train',       # selects the joint generator+estimator optimization code path
            num_workers=6,           # CSI loader processes per GPU; OTF loads nothing
            log_every=50,            # optimizer steps between train.jsonl records
            checkpoint_every_hours=1.0,
            keep_checkpoints=2,      # recovery checkpoints kept; full-validation and final ones are never pruned
            val_every_hours=1.0,     # fixed OTF scenes (+ simulated subset when sim_val_root is set)
            full_val_every_hours=24.0,  # full simulated split with per-sample errors, kept checkpoint
            val_samples=4096,        # fixed OTF validation scenes from val_seed
            val_seed=20260917,
            val_batch_size=None,     # None = batch_size
            sim_val_root=None,       # BeamFormer-Dataset root (shards/) or a directory of .mat files; CSI training defaults to csi_root's own split
            sim_val_split="validation",
            sim_val_samples=4096,    # hourly simulated subset; the full split is evaluated daily
            val_num_workers=8,
        )


class ARN_model:
    @staticmethod
    def typical_ARN(ARN_model_pretrained_model=None):
        """Beam Power Estimator (ARN): predicts the scale ratio α to recover absolute RSS from normalized beam spectra."""
        return SimpleNamespace(
            output_num=16,           # number of scale-ratio predictions averaged for robustness
            hidden_dims=512,         # feature dimension of the ARN transformer encoder
            ARN_model_pretrained_model=ARN_model_pretrained_model,
        )


class ARN_training:
    @staticmethod
    def add_train_ARN(config_original, config_name=None):
        """Attach stage-3 training config for the ARN; generator and estimator weights are frozen."""
        config = copy.deepcopy(config_original)
        if config_name is None:
            raise ValueError("You need input config name")
        config.training = SimpleNamespace(
            batch_size=400,          # larger batch than co-training; ARN is lightweight and converges quickly
            warmup_ratio=0.05,
            learning_rate=1e-5,
            random_seed=20042,       # distinct from stages 1 and 2
            model_save_path=os.path.join("ARN_saved_models", "{data}", config_name),
            epochs=10,               # stage-3 training epochs
            num_workers=6,           # CSI loader processes per GPU; OTF loads nothing
        )
        return config
