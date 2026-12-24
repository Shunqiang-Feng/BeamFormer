# BeamFormer: Transformer-based Beam Management for 6G Networks

BeamFormer finds the best beam of an antenna array from a few measurements. You measure the signal
strength (RSS) of 64 beams; the model reconstructs the RSS of 1,600 directions and returns the strongest one.

It trains for **any antenna array without a dataset**: multipath channels are synthesized on the GPU
during training. Training on ray-traced channel data (CSI), as in the paper, is supported too.

> **New since the paper: on-the-fly training.** In simulation, on-the-fly and CSI training are each best in their own domain, and
> lose little on average in the other (0.3 and 0.9 dB). Which one is better on real radios is not known yet.
> See [what is new and how it compares](docs/otf.md).

Project page with a live demo: [shunqiang-feng.github.io/BeamFormer](https://shunqiang-feng.github.io/BeamFormer/)

Paper: [*BeamFormer: Transformer-based Beam Management for 6G Networks*](https://dl.acm.org/doi/10.1145/3745756.3809229), MobiSys 2026

![Ground-truth and predicted beam spectra](figures/spectrum_grid.png)

## Install

```bash
conda create -n beamformer python=3.12 -y
conda activate beamformer
pip install -r requirements.txt
```

Run all commands below from the repository root.

## Try the demo

Download the demo data and the models of the paper (16×16 array), then draw the figures:

```bash
bash prepare_files.sh                        # creates mini_demo/
python -m beamformer.visualize_spectrum      # figures/spectrum_grid.png: true and predicted spectra
python -m beamformer.cdf_plot                # figures/cdf_comparison.png: comparison with the baselines
```

![Comparison with the baselines](figures/cdf_comparison.png)

## Train for your array

**1. Describe your array** in [`configs/array.py`](configs/array.py). Only the layout is required. Positions are in
wavelengths, so no carrier frequency or bandwidth is needed.

```python
config = SimpleNamespace(
    bs_array_layout_wavelength=rectangular_layout(16, 16),  # or a list of (x, y, z)

    # Optional
    max_theta=90,    # field of view: largest angle from broadside, in degrees
    num_beams=64,    # beams to measure; fewer is faster but less accurate
    ...
)
```

**2. Train.**

```bash
bash scripts/train.sh
```

This runs three stages on every visible GPU:

| Stage | Trains | Epochs |
|---|---|---|
| 1. `pre_train` | The spectrum estimator, with random beams | 3 |
| 2. `co_train` | The beams to measure, together with the estimator | 30 |
| 3. `arn` | The power estimator (ARN), which recovers the absolute RSS | 10 |

If training is interrupted, run the same command again to continue. The default batch of 120 per GPU needs
24 GB of memory; use `BATCH_SIZE=60 bash scripts/train.sh` for smaller GPUs.

**Training on CSI files** instead:

```bash
bash scripts/train.sh --data csi --csi-root /path/to/csi
```

`configs/array.py` must then describe the array of the files. See [docs/training.md](docs/training.md) for the
file format, single stages, validation and all other options.

## Use the model

```python
from beamformer import BeamFormer

model = BeamFormer.from_pretrained("saved_models/otf/co_train")

beams = model.beams()                      # complex [64, antennas]: the beams to measure
rss_dbm = measure(beams)                   # your hardware or simulator: 64 values, in the same order
result = model.predict(rss_dbm, db=True)   # leave out db=True for linear power

theta, phi = result.best_direction         # degrees
result.best_weights                        # complex [antennas]: the beam toward that direction
result.spectrum                            # [phi, theta]: relative RSS of every direction, 0 to 1
```

**Before connecting hardware, check the sign of your phases.** If your radio uses the opposite sign, apply the conjugate of
`beams` and `best_weights`. The phase, power and angle conventions are in [docs/inference.md](docs/inference.md).
It also has a simulated `measure` you can run right away.

## Dataset

You do not need a dataset to train BeamFormer. To reproduce the method of the paper, you can train on its
ray-traced CSI dataset (28 GHz, 16×16 array) instead:

- Raw data: [IEEE DataPort](https://ieee-dataport.org/documents/beamformer-ray-tracing-channel-dataset) or
  [S3](https://s3-west.nrp-nautilus.io/BeamFormer/dataset/homeoffice-communication-28G-raw-data.zip)
- Conversion to CSI files, also for other rectangular arrays: [BeamFormer-Dataset](https://github.com/Shunqiang-Feng/BeamFormer-Dataset)

Then train on the CSI files, with the default 16×16 array in `configs/array.py`:

```bash
bash scripts/train.sh --data csi --csi-root /path/to/csi
```

## Repository

| Path | Contents |
|---|---|
| [`configs/array.py`](configs/array.py) | Your array: the only file most users edit |
| [`configs/`](configs/) `pre_train.py`, `co_train.py`, `arn.py` | Settings of each training stage |
| [`configs/submodules.py`](configs/submodules.py) | Model size, synthesized scenes and training defaults |
| [`beamformer/`](beamformer/) | Model, training and inference code |
| [`docs/`](docs/) | [Training](docs/training.md) and [inference](docs/inference.md) in detail; [on-the-fly training compared with CSI](docs/otf.md) |

## Contact

Questions and problems are welcome: email Shunqiang Feng at [shunqiang@virginia.edu](mailto:shunqiang@virginia.edu).

## License

[MIT](LICENSE)
