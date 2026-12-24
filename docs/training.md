# Training in detail

For the short version, see [Train for your array](../README.md#train-for-your-array). Run all commands from the
repository root.

- [Data sources](#data-sources)
- [CSI files](#csi-files)
- [Synthesized scenes](#synthesized-scenes)
- [The three stages](#the-three-stages)
- [Interrupting and resuming](#interrupting-and-resuming)
- [Batch size and GPU memory](#batch-size-and-gpu-memory)
- [Validation and metrics](#validation-and-metrics)
- [Precision](#precision)

## Data sources

Only the origin of the RSS differs; the model and the three stages are the same.

| | `--data otf` (default) | `--data csi` |
|---|---|---|
| Data | Multipath scenes synthesized at every step | CSI files |
| Dataset needed | No | Yes |
| Array | Any layout | The array of the files |
| Epoch | 900,881 new scenes | One pass over the training split |
| Weights | `saved_models/otf/`, `ARN_saved_models/otf/` | `saved_models/csi/`, `ARN_saved_models/csi/` |

900,881 is the size of the training split of our CSI dataset, so equal epochs mean equal numbers of samples. For
synthesized scenes it only sets the number of steps (`samples_per_epoch` in `configs/submodules.py`).

## CSI files

Name the dataset with `--csi-root` or the environment variable `BF_CSI_ROOT`. It is either

- a directory of `.mat` files, all of which are used for training. For validation on CSI, give a separate
  directory with `--sim-val-root` (single-stage commands only); or
- a processed dataset with a `shards/` folder, whose training and validation splits are used.

`configs/array.py` must describe the array of the files.

**Files from [BeamFormer-Dataset](https://github.com/Shunqiang-Feng/BeamFormer-Dataset)** (variable `csi`): use the
values of its `config.m`. The antenna order is converted for you.

```python
bs_array_layout_wavelength=rectangular_layout(M_tx, N_tx, antenna_spacing_per_lambda)
```

`x` is the horizontal axis of the array (`N_tx`) and `y` the vertical one (`M_tx`). The files do not record
the antenna spacing, so a wrong spacing cannot be detected.

**Files from other tools**: save each sample as a `.mat` file with a variable `csi_data` of shape
`[subcarriers, rx, tx]`, with the transmit antennas in the order of your layout. Any layout works.

The number of subcarriers is read from the files. Only the first receive antenna is used.

To add noise, put this at the end of `pre_train.py`, `co_train.py` and `arn.py`:

```python
config.dataset.add_noise = True
config.dataset.snr_min = 10   # SNR in dB, the same for every sample; None = thermal noise at 290 K
```

Thermal noise uses `subcarrier_spacing_hz` of `configs/array.py`, or 240 kHz if it is not set.

## Synthesized scenes

Every step draws new scenes, and the RSS of all beams is computed directly from the paths. By default, each
scene has:

- 1 to 25 paths, with uniform phases and 0 to 50 dB of attenuation (uniform in dB);
- elevations uniform over the field of view and azimuths uniform over 360°;
- path lengths spread over 0.03 to 128 range bins, log-uniform between scenes.

A range bin is `c / bandwidth`. It decides whether two paths interfere or add in power, so scenes range from
fully coherent paths to paths that the bandwidth resolves. Everything is relative to the wavelength and the range bin,
which is why no carrier frequency, bandwidth or room size is needed. The user device has a single antenna,
and scenes have no noise. To change them, edit `otf` in `configs/submodules.py`.

## The three stages

`scripts/train.sh` runs these commands. Add `--data csi --csi-root /path/to/csi` to each to train on CSI.

```bash
accelerate launch -m beamformer.train     --config pre_train
accelerate launch -m beamformer.train     --config co_train
accelerate launch -m beamformer.train_ARN --config arn
```

1. **`pre_train`** trains the estimator with new random beams in every batch, so it learns to work with any beams.
2. **`co_train`** loads that estimator and trains it together with the Beam Generator, which learns the beams
   to measure. Only the estimator weights carry over; the optimizer and learning-rate schedule start again.
3. **`arn`** freezes the beams of stage 2 and trains a small network that estimates the RSS of the best direction. Skip
   it if you only need the direction.

**Every antenna stays on.** The beams of all stages vary only the phases. The model is generally more stable this
way: with some antennas off, the gain of the array no longer changes as expected.

A stage refuses weights trained on the other data source. To combine them on purpose, for example to pre-train on
synthesized scenes and co-train on CSI, name the weights:

```bash
accelerate launch -m beamformer.train --config co_train --data csi --csi-root /path/to/csi \
    --pretrained-estimator saved_models/otf/pre_train/estimator_epoch_final.pth
```

`beamformer.train_ARN` takes `--pretrained-generator` in the same way.

## Interrupting and resuming

Run the same command again to continue.

- Stages 1 and 2 save a checkpoint every hour and continue from the latest one with identical results.
- To stop cleanly, create a file named `STOP` in the run directory, e.g. `saved_models/otf/co_train/STOP`. The run
  saves at the next step and exits. Delete the file before continuing.
- Stage 3 cannot be resumed. Move its unfinished folder, `ARN_saved_models/<data>/arn`, away first.
- `run_config.json` records the settings, the code, the pretrained weights (as a hash) and the number of GPUs, but no paths, so
  you can share it with the weights. A run with different ones is refused:
  move the old `saved_models/<data>` and `ARN_saved_models/<data>` away to start again.
- A finished stage has a `FINISHED.json`. Check that file in your own scripts, because `accelerate launch` does not
  pass on the exit code of a stopped run.

## Batch size and GPU memory

The defaults are set for 4 GPUs: 120 samples each, 480 in total. With another number of GPUs, the total batch
changes, and so does the number of steps.

Set the batch per GPU with `BATCH_SIZE` for `scripts/train.sh`, or `--batch-size` for a single stage. To find the largest one
that keeps every GPU between 80% and 90% of its memory:

```bash
python -m scripts.calibrate_memory --config co_train --num-processes 4 --out calibration/co_train
```

`--total-steps` sets the length of the learning-rate schedule directly, and `--budget-hours` ends a run after a
given time.

## Validation and metrics

Stages 1 and 2 are evaluated before training, every hour and at the end, on a fixed set of synthesized scenes. With
`--sim-val-root`, or the validation split of a processed dataset, they are also evaluated on CSI: a fixed subset every
hour, and the whole split once a day and at the end.

In the run directory:

| File | Contents |
|---|---|
| `metrics/train.jsonl` | Loss, learning rate, samples per second and GPU memory |
| `metrics/val.jsonl` | Hourly validation: spectrum error (MSE) and beam-selection loss |
| `metrics/val_full.jsonl`, `val/` | Full validation, with the error of every sample |
| `checkpoints/` | Checkpoints for resuming |
| `*_epoch_final.pth` | Final weights |

The beam-selection loss is the RSS lost, in dB, by using the predicted direction instead of the best one.

## Precision

`training.precision`, or `--precision`, is the only switch. The default `bf16` runs the body of the estimator in
bfloat16; RSS, output and loss keep full precision. Use `fp32` on GPUs without bf16.
