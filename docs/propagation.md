# Generate a 2 MHz acoustic field

Use [the propagation module](../src/twsim/propagation.py) to simulate a different temporal window. The packaged receiver example can run independently of this step.

This module models one broadside transmit event from a 16 × 16 array. A matched water run provides a reference for subtracting the direct pulse and estimating transmission loss. Both runs use the same 6 MRayl backing. The solver produces transmit magnitudes and background echo waveforms. The receiver model adds local blood and tissue scattering.

## Input anatomy

Provide a local CT volume in Hounsfield units (HU). Choose the array pose before resampling. The origin is the center of the active face. The positive depth axis points into the head. In the study's right-temple geometry, the two lateral axes point approximately anteriorly and superiorly in the probe plane.

The input file is a finite `float32` NumPy array of shape `(527, 380, 380)` in depth, anterior and superior order. Index `[25, 190, 190]` lies at the origin and the spacing is 0.12 mm on each axis. The numerical absorbing layer is added automatically.

For a CT with a voxel-to-world affine, supply the probe pose in the same world frame. Both transforms must use millimeters. In `probe_to_world`, the first three columns contain the orthonormal probe axes and the last column contains the array origin. The following example assumes the CT array contains calibrated HU.

```python
import numpy as np
from twsim.propagation import sample_ct

ct = np.load("ct_hu.npy", mmap_mode="r", allow_pickle=False)
voxel_to_world = np.load("voxel_to_world.npy", allow_pickle=False)
probe_to_world = np.load("probe_to_world.npy", allow_pickle=False)
probe_to_voxel = np.linalg.solve(voxel_to_world, probe_to_world)
np.save("head.npy", sample_ct(ct, probe_to_voxel))
```

Inspect the sampled skull and coupling gap before simulation. The model classifies low-density exterior voxels as water and requires water across the active face. Voxels outside the CT are assigned −1024 HU. Ensure the intended intracranial region lies inside the scan. Cropped anatomy or air cavities on the beam path can invalidate the water approximation.

## Run the solver

Install the optional dependency with `python -m pip install ".[propagation]"`. Supply a local [k-Wave](https://www.k-wave.org/) C++ executable supporting HDF5 v1.2 and full-grid pressure extrema. No executable is bundled. These commands generate new files. Replace the solver argument with the path to your executable.

```sh
python -m twsim.propagation --solver ./kspaceFirstOrder-CUDA --water --output fields/water.npz
python -m twsim.propagation --solver ./kspaceFirstOrder-CUDA --hu head.npy --output fields/head.npz
```

Run one solve at a time on a suitably provisioned machine. The padded grid contains 567 × 420 × 420 cells and runs for 11,700 steps. Each full scalar field requires about 400 MB in single precision. Solver workspaces need additional memory. The temporary HDF5 files require several gigabytes of free space beside the output. The module removes them when the command exits normally or raises an exception. It refuses to replace an existing output.

## Output and interpretation

Load each archive with `np.load(path, allow_pickle=False)`. Use both archives from the same acquisition geometry.

| Array | Meaning |
|---|---|
| `p_elem`, `t` | Pressure in Pa for 256 elements and 11,700 samples, with time in seconds at 150 MHz. Each channel averages 36 receive taps. |
| `elem_centers_m` | Two lateral coordinates per element in meters. Index order is 16 times the anterior index plus the superior index. |
| `tx_amp_0p5mm`, `amp_unit` | Half the peak-to-peak pressure divided by the nominal 100,000 Pa source amplitude. Scale by the desired source pressure in the linear model. |
| `xo`, `uo` | Axes in meters on the saved 0.5 mm grid. Depth spans 0–60 mm. Both lateral axes span −22 to 22 mm. |
| `c_0p5mm`, `cls_0p5mm` | Head only. Sound speed in m/s and material labels on the saved grid. Labels 0 through 4 denote water, fat, muscle, brain and bone. |
| `x`, `i0`, `dx`, `axis_cls` | Fine-grid depth coordinates, face index, spacing in meters and centerline material labels. |

The fixed pulse is a two-cycle Gaussian-windowed sinusoid. The code maps CT density to bone speed, classifies tissue behind bone as brain and omits shear waves and a separate cerebrospinal fluid layer. The study converted the attenuation coefficient throughout the CT grid to a power-law exponent of 1.1. Its separate water reference used the original water coefficient. This implementation preserves that convention.

The stored transmit maps discard phase. The pressure difference between head and water includes echoes from soft tissue. A predicted response to moving blood also requires a receiver model, target coordinates and a decision rule. Treat results as conditional simulations. The comparison with measured skull fields in the paper leaves absolute pressure and focal volume uncertain.

## Connect the fields to a receiver

Select a target in millimeters in the probe frame. The receiver searches for a nearby grid location where all 16 sites lie in the brain class. These example coordinates refer to H1. Choose coordinates appropriate for the new anatomy.

```python
from twsim import receiver

shot = receiver.prepare("fields/head.npz", "fields/water.npz",
                        target_mm=(29.48, 6.52, 3.83))
receiver.save(shot, "fields/receiver.npz")
```

For new fields, the default digitizer scale uses twice the peak of the simulated background in the 18–52 µs gate. To reproduce H1 from the study fields, use the recorded settings `pressure=697500.0, rail=183840.0, head_index=1` in the call to `prepare`. Calculating the scale again from the rounded pressure can move samples across quantizer thresholds. These model parameters are for simulation.

Before a run, check `shot.center_mm` for the selected location and `shot.outside` for the fraction of absolute receive weight lost to the gate. A new field requires its own calibration. The included H1 reference numbers only apply to the supplied model.
