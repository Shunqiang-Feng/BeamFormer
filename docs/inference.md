# Using a trained model

```python
from beamformer import BeamFormer

model = BeamFormer.from_pretrained("saved_models/otf/co_train", arn="ARN_saved_models/otf/arn")
result = model.predict(measure(model.beams()))
```

`from_pretrained` reads the array, field of view and number of beams from `run_config.json`, so keep that file next
to the weights. `configs/array.py` is not used here. A folder without the file, such as
`mini_demo/saved_models`, is taken for the 16×16 models of the paper.

## Try it without hardware

This `measure` simulates one path, 30° from broadside at 45° azimuth. Put it before the code above:

```python
import numpy as np

def measure(beams):
    theta, phi = np.radians([30, 45])
    direction = [np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]
    channel = np.exp(2j * np.pi * model.array @ direction)   # model.array: positions in wavelengths
    return np.abs(beams @ channel) ** 2
```

`result.best_direction` should be close to `(30, 45)`; the directions are on a grid of about 5°.

## Results

| Field | Shape | Meaning |
|---|---|---|
| `best_direction` | `(theta, phi)` | Best direction in degrees |
| `best_weights` | `[antennas]` | Weights of the beam toward it |
| `spectrum` | `[phi, theta]` | Predicted RSS of every direction, scaled to 0 to 1; its axes are `model.phis` and `model.thetas` |
| `peak_rss` | scalar | RSS expected in the best direction, in the unit of the input; `None` without `arn` |

For several users at once, pass RSS of shape `[batch, num_beams]`; every field then gains a leading batch axis.

## Conventions

A mismatch here gives wrong directions without an error.

- **Order.** RSS values are in the order of `model.beams()`, and weights in the order of the antennas in the layout.
- **Phase.** Weights multiply the antenna signals as they are, without conjugation. A path from direction `d` reaches
  the antenna at position `p` (in wavelengths) with phase `+2π d·p`. If your phases have the opposite
  sign, apply the conjugate of `beams` and `best_weights`.
- **Angles.** `theta` is the angle from broadside (+z), and `phi` runs from the x axis toward the y axis.
- **RSS** is power averaged over the band, linear by default. Pass `db=True` for dB or dBm. A gain common to all
  beams does not matter.
- **Power.** Every beam has the same total power, spread equally over its antennas. The models of the paper switch
  some antennas off. If your hardware drives each active antenna at a fixed power, then divide the linear RSS of
  each beam by its number of active antennas, `(abs(beams) > 0).sum(axis=1)`. Newly trained models use every antenna
  and need no correction.
