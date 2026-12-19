# twsim · Simulating ultrasound brain sensing through the skull

**Could a headset tell the difference between a small change in blood flow inside your brain and a slight shift of the headset itself?**

**twsim** is an open-source Python simulator for exploring that question before building a prototype. It models an ultrasound probe at the temple, the sound that travels through the skull, and the echoes that reach the probe. You can give different signal-processing methods the same echoes and see which ones detect a change you put there.

[Run the example](#run-the-example) · [Read the paper](paper/twsim.pdf) · [Explore the results](docs/results.md)

## What would the headset hear?

When a region of the brain becomes active, nearby blood vessels often supply it with more blood. [Functional ultrasound](https://pubmed.ncbi.nlm.nih.gov/21725300/) uses those local changes as an indirect sign of brain activity.

A probe sends short pulses of sound above the range of human hearing. A tiny fraction of that sound bounces back from red blood cells. Because the cells move between pulses, their echoes change. By comparing many pulses, the probe can pick out echoes from moving blood and track how strong they are.

The temple is a useful place to try this because the skull can be relatively thin there. Even so, bone weakens and distorts the sound. The skull also sends back much stronger echoes than the blood does. A small movement can change those echoes enough to look like a blood response.

## Why simulate it?

Imagine testing a future brain–computer interface (BCI) while someone listens to a sentence. The signal rises just as the sentence starts. Did blood flow change in the region you were watching, or did the person move?

In software you can separate the two possibilities.

- **Change the blood signal.** Make the echoes from blood 10% stronger in power in a small patch of brain. Keep the amount of motion steady. Can the headset detect the change?
- **Change the motion.** Leave the blood signal unchanged and increase movement. How often does the headset report a change anyway?

A filter that removes every echo would look perfect on the second test and fail the first. Running both tells you whether a quieter signal is actually more useful.

## How the simulation works

![A cross-section through the right temple, the strength of the transmitted pulse and the background echoes received by the array](paper/figures/window.png)

*Follow one simulated pulse from left to right. **A** shows the probe against the right temple and a target about 3 cm deep. **B** shows how much sound reaches each location. **C** shows what each of the probe’s 256 elements hears over time, before adding echoes from moving blood and nearby tissue. [How we made this example](DATA.md).*

1. **Place the probe.** A CT scan supplies the shape of the skull and surrounding tissue. The example places a virtual probe over the right temple and selects a 3 × 3 mm target in the brain.
2. **Send a pulse.** A 3D acoustic simulation calculates where the sound goes and which echoes return from the surrounding anatomy. The simulator saves these results so you can reuse them.
3. **Add moving blood and tissue.** For each pulse, twsim models how blood cells and tissue contribute to the echoes. It adds movement, electronic noise and the rounding that occurs when the probe converts each signal to numbers.
4. **Listen for a change.** The receiver combines the signals from the probe elements to focus on the target. It filters out unwanted echoes and compares two sets of recordings. Because you know what changed, you can count both detections and false alarms.

The simulated change is in **blood echo power**, a measure of the strength of the returning sound. A 10% increase in that power does not imply 10% more blood. Blood speed and filtering also affect the measurement. The listening task illustrates a possible application. The simulator does not generate brain responses to speech or decode words.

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
