# twsim · Simulating ultrasound brain sensing through the skull

[![arXiv:2612.37103](https://img.shields.io/badge/arXiv-2612.37103-b31b1b.svg)](https://arxiv.org/abs/2612.37103)

**Can an ultrasound headset tell whether blood flow in your brain changed or the headset just moved?**

**twsim** is an open-source Python simulator for testing ultrasound headset designs before building a prototype. You place a virtual probe at the temple and simulate the echoes it would hear through the skull. You can then replay the same recording through different filters to see which ones preserve a faint blood signal.

[Run the example](#run-the-example) · [Read the paper (PDF)](paper/twsim.pdf) · [Explore the results](docs/results.md) · [Cite the paper](#citation-and-license)

## What would the headset hear?

When a brain region becomes active, blood flow to that region often increases. [Functional ultrasound (fUS)](https://pubmed.ncbi.nlm.nih.gov/21725300/) tracks local changes in the blood supply as an indirect sign of brain activity.

An ultrasound probe sends short pulses of sound above the range of human hearing. Some of that sound bounces back from red blood cells. The cells move between pulses, so their echoes change. The probe uses these differences to distinguish moving blood from stationary tissue.

The skull can be relatively thin at the temple. Even there, bone weakens and distorts the sound. The skull itself produces much stronger echoes than blood does. If the probe shifts slightly, those echoes change too.

## Why simulate it?

Imagine testing a wearable brain–computer interface (BCI) while someone listens to a sentence. The signal from the region you are watching gets stronger. Did blood flow change there, or did the listener move?

With a real recording, you may have no independent way to tell. In twsim you control each effect separately.

- **Change the blood signal.** Increase the power of the blood echoes in one region by 10% while keeping motion steady. Can the headset detect the increase?
- **Change the motion.** Increase movement while keeping the blood signal constant. How often does the headset report a change anyway?

A filter that removes every echo would look perfect on the second test and fail the first. That’s why you need both.

## How the simulation works

![A cross-section through the right temple, the strength of the transmitted pulse and the background echoes received by the probe](paper/figures/window.png)

*Follow a pulse from left to right. **A** shows the probe and the target about 3 cm inside the head. **B** shows how much sound reaches each location. **C** shows the background echoes at each of the probe’s 256 sensors, before adding the local blood and tissue signals. [Source and processing](DATA.md).*

1. **Place the probe.** A CT scan supplies the shape of the skull and surrounding tissue. The example uses a 3 × 3 mm target behind the right temple.
2. **Trace the sound.** A 3D simulation calculates where the pulse travels and which echoes return. Saving these results lets you test new filters without repeating the expensive calculation.
3. **Build the recording.** For each pulse, twsim adds echoes from moving blood and tissue, shifts background echoes to simulate motion, and adds electronic noise. It then converts each sensor’s signal into digital samples.
4. **Look for a change.** The receiver combines the signals to focus on the target, filters out unwanted echoes and compares two sets of recordings. Each method gets the same samples, so you can compare detections and false alarms directly.

**What the 10% means.** You set the strength of the blood echoes in the model. A 10% increase in echo power does not imply 10% more blood. Blood speed and filtering also affect the measurement. The simulator does not predict how the brain responds to a sentence or decode speech.

## Run the example

The example starts from a saved sound calculation for one head, **H1**. It runs on a laptop CPU without a scanner, a GPU or a separate data download.

Use Python 3.11 or later. With a virtual environment active, run these commands from the repository root.

```sh
python -m pip install .
python examples/temple_replay.py
```

Each trial compares five half-second clips before a possible change with five after it. The example reuses the study’s random seeds. A full replay took about 22 seconds on an Apple M4 Max.

### Read the output

Each number is the fraction of trials in which the receiver reported a stronger blood signal. The four columns use the same recordings.

- `band` is the baseline. It keeps echoes that vary within a chosen range of frequencies.
- `spatial` also tries to separate the target from nearby sources.
- `calibrated` uses one extra second of recordings to learn and suppress recurring background echoes.
- `both` applies calibration and spatial filtering together.

```text
Condition                band     spatial  calibrated        both
No change             0.02539     0.02417     0.02441     0.02417
Motion rises          0.69678     0.67822     0.02563     0.05566
Target +10%           0.03540     0.03491     0.04272     0.04419
Target +100%          0.03784     0.03442     0.47119     0.72363
```

Start with **Motion rises**. The blood signal stayed the same, so every positive call was a false alarm. In this head, the baseline raised a false alarm about 70% of the time. Calibration brought that down to about 3%.

Now compare **Target +10%** with **No change**. With calibration, the receiver detected the small increase in only 4.3% of trials and raised a false alarm in 2.4%. Reducing false alarms helped, but the small change was still hard to detect. **Target +100%** tests a doubling at a higher steady motion speed.

The script checks 140 rates against [the saved results](results/isolation/rates.csv). For a quick installation check without the table, run `python examples/temple_replay.py --pilot`.

## Does the result hold across different heads?

We repeated the comparison in [20 head models built from CT scans](docs/results.md). With blood unchanged, we increased the speed of movement from 0.30 to 0.45 mm/s.

| Receiver | Mean false-alarm rate |
| --- | ---: |
| Baseline | 38.06% |
| Spatial filtering | 48.14% |
| Calibration | 5.31% |
| Calibration and spatial filtering | 5.57% |

**A sharper focus did not make the headset more reliable.** The spatial filter isolated the target better, yet it mistook movement for a blood change more often.

Calibration alone reduced false alarms in 19 of 20 heads, but the mean still exceeded our 2.275% target. When speed rose from 0.30 to 1.00 mm/s, even the calibrated receiver raised false alarms in 99.23% of trials.

At steady motion, every receiver fell short of our goal of detecting a change in 80% of five-second trials, averaged across heads. The results apply to these simulations. The sensitivity of a wearable prototype in people remains an open question.

### What to test on a prototype

Test both increasing and decreasing motion while holding blood flow constant. Then introduce a known change in flow and check how much of that signal survives filtering.

We saw why this matters in a [separate experiment with flat layers of simulated bone](docs/shear.md). At one placement, calibration removed most of the target signal. It reduced false alarms when motion increased and raised them when motion slowed.

For a real-world example of the measurement challenge, [Vienneau and colleagues](https://pubmed.ncbi.nlm.nih.gov/41926414/) measured blood changes through adult skulls during breath holding. They used head fixation and motion compensation. That experiment used different hardware and did not test this simulator.

## Change the experiment

The example starts after the 3D sound calculation. You can reuse it to test a new filter. To change the probe position or the shape of the skull, you need to calculate the sound field again.

| Question | Starting point |
| --- | --- |
| What if I move the probe or use my own CT scan? | [Generate new sound fields with k-Wave](docs/propagation.md) |
| What if the blood moves more slowly or the electronics have less precision? | [Model the signals at each sensor](src/twsim/receiver.py) |
| Can a different filter reject motion without losing the target? | [Change the receiver](src/twsim/isolation.py) |
| How small a change can I detect? | [Set the change sizes and frequency range](src/twsim/detection.py) and [inspect the decision rule](src/twsim/detection_stats.py) |

The optional k-Wave workflow uses a separate solver and a CT volume you supply. It models a 2 MHz pulse sent straight ahead. The 20 head models treat bone as a fluid, so they omit shear waves. They approximate the return from each local source using straight paths and an estimated transmission loss. The repository includes summary tables for all 20 models. It excludes participant scans and full 3D sound fields.

## Reproduce the research

<details>
<summary>Run the other experiments and tests</summary>

Run the [filter and detection study](docs/results.md) on H1 to see how much sensitivity is lost at each step from blood echoes to the final recording.

```sh
python examples/receiver_studies.py
```

Use the [flat-layer experiment](docs/shear.md) to compare increasing and decreasing motion, target loss and digitizer rounding. These commands use the saved scores. Add `--replay one` to the first command to regenerate one set of paired signals.

```sh
python examples/shear_check.py
python examples/shear_check.py --condition reverse
python examples/plate_controls.py
```

The H1 replay allows one trial grouping in 4,096 to differ per rate because computers can round samples differently. Run the receiver and signal-processing checks with `python -m unittest discover -s tests`. The reference runs used Python 3.11, NumPy 2.2.6, SciPy 1.15.3 and threadpoolctl 3.6.0.

</details>

<details>
<summary>Build the preprint, package the arXiv source and regenerate the figures</summary>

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

Figure generation used Matplotlib 3.10.9.

</details>

## Citation and license

Cohen Hillel, A. (2026). *Simulating Ultrasound Brain Sensing Through the Human Skull: An Open-Source Framework for Wearable BCI Design.* [arXiv:2612.37103](https://arxiv.org/abs/2612.37103) (preprint). [DOI: 10.48550/arXiv.2612.37103](https://doi.org/10.48550/arXiv.2612.37103)

The [MIT license](LICENSE) covers the original software. The paper, figures and data are separate. See [data sources and terms](DATA.md) for credit and reuse information.
