# Simulating Ultrasound Brain Sensing Through the Human Skull

**An Open-Source Framework for Wearable BCI Design**

Adam Cohen Hillel · December 2026

[Paper (PDF)](paper/twsim.pdf) · [LaTeX source](paper/twsim.tex) · [Simulation results](docs/results.md) · [Acoustic model](docs/propagation.md) · [Data and attribution](DATA.md)

**twsim** simulates what a wearable ultrasound probe at the temple could measure when blood scattering changes in a small region of the brain. You can change the receiver, hold the simulated echoes fixed and test how often movement alone triggers a detection.

![CT-derived temporal window, simulated transmit pressure and the returning signals at 256 elements](paper/figures/window.png)

*Figure 1. A simulated 2 MHz transmission through the right temple. The circle marks the target, 29.5 mm from the array. The last panel shows the background echoes before adding local scatterers. [H1 source and processing](DATA.md).*

## What the study found

In 20 CT-derived head models, a spatial filter isolated the target more tightly but increased false detections when motion rose. For a change from 0.30 to 0.45 mm/s with blood scattering held constant, the mean false-alarm rate was 38.06% with the original receiver and 48.14% with the spatial filter. One second of prior echo calibration reduced that rate to 5.57% with the spatial filter and 5.31% without it.

**Design implication.** Compare receivers on motion-only trials as well as on localized blood changes. The calibrated receiver still exceeded the 2.275% false-alarm target. No tested receiver achieved 80% mean detection in five seconds under steady motion.

The model prescribes changes in local blood echo power. It does not establish a blood-volume threshold, predict the sensitivity of a real headset or demonstrate speech decoding.

### How much does the skull model matter?

The 20 head models treat bone as a fluid. A [separate experiment with fluid and elastic plates](docs/shear.md) exposed a failure mode. In one placement calibration removed most of the target signal. It reduced false alarms when motion increased but raised them when motion slowed. Testing before digitizer rounding changed that pattern. These idealized layers cannot supply a correction for the 20 heads.

## Run the example

The examples were tested with Python 3.11. From the repository root, install the package and run a short pilot.

```sh
python -m pip install .
python examples/temple_replay.py --pilot
```

The full example regenerates blood, tissue motion, background echoes, noise and quantization using the supplied H1 receiver. It compares four processing paths on the same digitized samples. Once dependencies are installed, the example runs offline on a CPU.

```sh
python examples/temple_replay.py
```

The final line of the comparison reports the largest discrepancy across 140 reference rates. On an Apple M4 Max all 140 matched in about 22 seconds, with a sampled peak of 354 MiB. Small numerical differences between platforms can change quantizer rounding. The check allows one trial grouping in 4,096 per rate.

Run the second example to reproduce the H1 filter comparison and detection curves.

```sh
python examples/receiver_studies.py
```

This second example checks two filters at two motion levels and four stages of the signal chain at nine change sizes. Both examples use the original seeds and verify reproducibility on one development case. The [tables](docs/results.md) cover all 20 models.

To reproduce the separate plate comparison from saved synthetic scores, run the third example. Add `--replay one` to regenerate the incident pulse, reflections and receiver signals for one paired block.

```sh
python examples/shear_check.py
python examples/shear_check.py --condition reverse
python examples/plate_controls.py
```

## Change the experiment

| Change | Where to start | What can be reused |
| --- | --- | --- |
| Probe placement or anatomy | [Generate a head and matched water field](docs/propagation.md) | Keep the array and pulse settings. Recalculate propagation. |
| Blood speed, tissue motion or converter resolution | [Channel model](src/twsim/receiver.py) | Reuse the fields and regenerate the affected signals. |
| Echo rejection or spatial unmixing | [Calibration and reconstruction](src/twsim/isolation.py) | Apply different weights to identical events. |
| Blood power or Doppler band | [Detection study](src/twsim/detection.py) | Reuse the same background draws across changes. |
| Statistical decision | [Assignment test](src/twsim/detection_stats.py) | Hold clip IDs fixed across methods. |

The H1 example begins after 3D propagation. The optional [k-Wave workflow](docs/propagation.md) takes a probe-aligned CT volume and an external solver. It models one 2 MHz broadside pulse. The return from individual scatterers uses straight paths and an approximate transmission factor. The release contains no participant scans or full field archives.

## Build the preprint

The [LaTeX source](paper/twsim.tex) includes the bibliography. All five figures are in the repository. Building the paper requires no simulation data or Python installation. From the repository root, run pdfLaTeX twice to resolve the references. We tested this revision with TeX Live 2026.

```sh
(
  cd paper &&
  pdflatex -halt-on-error twsim.tex &&
  pdflatex -halt-on-error twsim.tex
)
```

To prepare the [arXiv source archive](https://info.arxiv.org/help/submit_tex.html), run the following from the repository root. This writes a fresh ZIP with the manuscript at the top level and only the five cited figure PDFs. Select pdfLaTeX when compiling the source.

```sh
(
  cd paper &&
  zip -Xq - twsim.tex figures/window.pdf figures/tile.pdf \
    figures/repeat_filter.pdf figures/blood_reference.pdf figures/decisions.pdf
) > twsim-arxiv.zip
```

### Regenerate the figures

The [figure scripts](scripts/) read the H1 example and study tables. To regenerate all five figures before building the preprint, run these commands from the repository root.

```sh
python -m pip install ".[figures]"
python scripts/plot_window.py
python scripts/plot_results.py
```

Run the receiver and signal-processing checks with `python -m unittest discover -s tests`. The reference runs used Python 3.11, NumPy 2.2.6, SciPy 1.15.3 and threadpoolctl 3.6.0. Figure generation used Matplotlib 3.10.9.

## Citation and license

Cohen Hillel, A. (2026). *Simulating Ultrasound Brain Sensing Through the Human Skull: An Open-Source Framework for Wearable BCI Design.* [Manuscript](paper/twsim.pdf).

The [MIT license](LICENSE) covers the original software. The paper, figures and data are separate. See [data sources and terms](DATA.md) for credit and reuse information.
