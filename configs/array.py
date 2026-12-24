"""Your antenna array. This is the only file you need to edit for a new platform.

Everything is normalized: positions are in wavelengths, so no carrier frequency,
bandwidth or room size is needed.

Training on CSI files (--data csi)? Describe the array they were generated with. For BeamFormer-Dataset
that is rectangular_layout(M_tx, N_tx, antenna_spacing_per_lambda), with the values of its config.m.
"""

from types import SimpleNamespace


def rectangular_layout(rows, cols, spacing_wavelength=0.5):
    """Antenna positions of a uniform rectangular array."""
    return tuple(
        (col * spacing_wavelength, row * spacing_wavelength, 0.0)
        for row in range(rows)
        for col in range(cols)
    )


config = SimpleNamespace(
    # Required: (x, y, z) of every antenna in wavelengths, in the order of the beam weights.
    # Any 1D, 2D, sparse or 3D array works, e.g. ((0, 0, 0), (0.5, 0, 0), (0.1, 0.4, 0)).
    bs_array_layout_wavelength=rectangular_layout(16, 16),

    # Optional
    max_theta=90,                # field of view: largest angle from broadside, in degrees
    num_beams=64,                # beams measured per alignment; fewer is faster but less accurate
    num_subcarriers=128,         # frequency points averaged into one RSS value; CSI files bring their own
    subcarrier_spacing_hz=None,  # only sets the thermal-noise bandwidth when noise is added to CSI
)
