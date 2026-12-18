# Data and attribution

The [MIT license](LICENSE) covers the original simulator code, examples in Python, plotting scripts, tests and software documentation. The manuscript, figures and data are separate works. This project bundles no third-party solver, CT or MRI scans.

## Worked example

The H1 model derives from Alexander Hunold, Daniel Güllmar and Jens Haueisen, [CT Dataset of a Human Head](https://doi.org/10.5281/zenodo.3374839) (2019), licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Figures 1 and 2 and the example use derived values from this source. Credit the original authors and Adam Cohen Hillel for the simulation and processing. Indicate changes when adapting them.

- [h1_receiver.npz](examples/h1_receiver.npz) contains simulated channel responses, reconstruction weights, head-minus-water waveforms, sampling windows, receiver scale and target coordinates. The model maps CT values to acoustic properties and reduces a 3D pressure simulation to a local receiver model.
- [h1_section.npz](examples/h1_section.npz) contains the material classes, transmit magnitudes and grid coordinates for one simulated section. It was sampled at 0.5 mm spacing for the illustration.

The [Human Connectome Project group contrast](https://identifiers.org/neurovault.image:3142) guided approximate placement. It is the group language task contrast between story and math. No task images or participant responses are distributed here.

## Study tables

The [result tables](docs/results.md) contain numerical outputs from simulations. H1 is the example above. H2–H20 used the [SynthRAD2023 dataset](https://doi.org/10.5281/zenodo.7260705) described by [Thummerer et al.](https://doi.org/10.1002/mp.16529). The source dataset has [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) terms. We report model indices and derived performance statistics. These are simulated measurements. No individual clinical images, full acoustic volumes or clinical identifiers are included. The software license grants no rights to third-party datasets.

## Synthetic plate study

The [clip table](results/shear/clips.csv) contains simulated scores for homogeneous fluid and elastic plates. The [transfer table](results/shear/transfer.csv) records target and noise gains. The [unrounded scores](results/shear/unrounded.csv) come from a paired replay of the selected 4 mm case. The two thicknesses are controlled design inputs. These calculations use no medical images. See the [plate model and results](docs/shear.md) for the assumptions and data layout.

## Experimental references

The manuscript cites the [UCL skull measurements](https://doi.org/10.5522/04/28025240), [numerical benchmarks](https://doi.org/10.5281/zenodo.6020543) and [Twente flow chamber recordings](https://huggingface.co/datasets/nvidia/Open-H-RF/tree/4d1c88e8898a68f2d91e09c4b0259fc9638a72fc/twente-vortexflow). Obtain those files and their reuse terms from the cited sources.
