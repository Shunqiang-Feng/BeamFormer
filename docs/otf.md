# On-the-fly training: what is new, and how it compares

The models of the MobiSys 2026 paper were trained on ray-traced channels (CSI). This release can also train
**on the fly (OTF)**: it synthesizes multipath channels on the GPU while it trains. This page says what changed, how the
two compare in simulation, and what has not been tested yet.

## What is new

| | Paper | This release (default) |
|---|---|---|
| Training data | Ray-traced CSI, generated beforehand | New random scenes at every step |
| Dataset to download | Yes | No |
| Antenna array | The array of the dataset | Any layout, set in `configs/array.py` |
| Learned beams | Phases, and which antennas are on | Phases only, with every antenna on |

Training on CSI is still supported with `--data csi`. How scenes are drawn is described in
[Synthesized scenes](training.md#synthesized-scenes).

The weights of the paper still work, but the results below are from newly trained models, not from those of the paper.

## Results in simulation

The two models below differ only in their training data: same size (the default), same three stages, same number of
samples, 16×16 array, 64 measured beams. The score is the **beam-selection loss**: the signal strength lost, in dB, by using
the predicted direction instead of the best of all 1,600. Lower is better. The beam sweep measures 64 beams in evenly
spread directions and keeps the strongest. Each test has 20,000 samples.

**Mean loss of each model in each domain**

| | Tested on ray-traced CSI | Tested on synthesized scenes |
|---|---|---|
| **Trained on CSI** | **0.45 dB** (in-domain) | 2.36 dB (cross-domain) |
| **Trained on the fly** | 0.74 dB (cross-domain) | **1.42 dB** (in-domain) |
| Beam sweep | 6.67 dB | 5.98 dB |

**Each way of training is best in the domain it was trained on, and the average cost of going cross-domain is small:** 0.3 dB for
the OTF model on ray-traced channels, and 0.9 dB for the CSI model on synthesized scenes. Both stay far ahead of the sweep. **Which
one is better in the real world is not known yet.**

### Details

**Ray-traced CSI (test split)**

| | Mean | 90th percentile | 99th percentile | Within 1 dB |
|---|---|---|---|---|
| Trained on CSI | **0.45** | **0.69** | **9.5** | **92.4%** |
| Trained on the fly | 0.74 | 1.00 | 23.1 | 90.0% |
| Beam sweep | 6.67 | 13.40 | | |

**Synthesized scenes**

| | Mean | 90th percentile | 99th percentile | Within 1 dB |
|---|---|---|---|---|
| Trained on CSI | 2.36 | 3.55 | 39.2 | 79.8% |
| Trained on the fly | **1.42** | **1.61** | **36.5** | **86.5%** |
| Beam sweep | 5.98 | 12.89 | | |

- **The CSI test is strongly in-domain for the CSI model.** Its test positions are new, but they are in the same building as
  the training positions. The OTF model has never seen a ray-traced channel.
- **The rare misses are larger with OTF training** on ray-traced channels: see the 99th percentile. They happen mostly when several
  paths are about equally strong, for example when the direct path is blocked.
- **Part of the CSI model's advantage carries over to other rooms.** Indoor reflections come mostly from near the horizontal
  plane; a model trained on CSI learns this, while an OTF model treats all directions alike. In a simple simulated room with the
  direct path blocked, the CSI model was better (0.8 against 1.9 dB, small models). With the same paths turned by 90°, the
  advantage was gone: both lost 2.1 dB.

We have not compared the two on ray-traced channels of another building, which would be the fairer test.

**Which one to use.** Train on the fly for a new array, or when you have no channel data. Train on CSI when you have data that
resembles your deployment.

To repeat the comparison:

```bash
python -m scripts.evaluate --csi-root /path/to/processed-csi \
    otf=saved_models/otf/co_train csi=saved_models/csi/co_train
```

## Scene complexity

Synthesized scenes have 1 to 25 paths by default. This is hard on purpose, to keep the model robust in challenging conditions:
multipath is often more severe than in the ray-traced dataset. On average, a synthesized scene has 3.5 separate directions
within 10 dB of the strongest, and a ray-traced channel 2.5 (1,500 samples each).

More paths mean larger errors. Mean loss of a small model trained on the fly, with 64 beams:

| Paths in the scene | 1 | 3 | 5 | 10 | 25 |
|---|---|---|---|---|---|
| Mean loss (dB) | 0.03 | 0.11 | 0.23 | 0.76 | 3.96 |

This is one reason why the errors on synthesized scenes are somewhat higher than those reported in the paper (90th percentile
1.61 dB, against 0.66 dB in the paper). On ray-traced channels, the model trained on CSI has 0.69 dB, close to the paper. The test
sets and models are not the same as in the paper, so compare these numbers only roughly.

You can adjust the number of paths to your environment, with `min_paths` and `max_paths` under `otf` in
[`configs/submodules.py`](../configs/submodules.py). Fewer paths make training easier, but the model may be less robust in rich
multipath.

## Not evaluated yet

- **Real radios.** The measurements with 28 GHz radios in the paper used the paper's models. Models trained on the fly have
  not been fully evaluated on real hardware, so we do not know whether OTF or CSI training works better there. Compare the chosen beam with a sweep before you rely on it.
- **Few beams.** Smaller models trained on the fly with 16 measured beams did worse than a sweep with 16 beams. Use
  32 or more; we tested 64 the most.
- **Other arrays.** An 8×8 array and a 64-antenna array of four rings were tested on synthesized scenes only (mean loss 0.15 and
  0.18 dB).

Questions, problems or results from your own hardware are welcome: email Shunqiang Feng at
[shunqiang@virginia.edu](mailto:shunqiang@virginia.edu).
