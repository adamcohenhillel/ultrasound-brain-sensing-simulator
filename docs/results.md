# Reproducing the receiver comparisons

Run `python scripts/plot_results.py` from the repository root with NumPy and Matplotlib installed. The script reads the published simulation results and writes Figures 3–5 to `paper/figures/`. It needs no acoustic solver.

H1–H20 identify the same 20 development head models throughout. The three experiments use separate draws of the motion, blood and noise signals. Compare methods within an experiment before averaging across heads. Each head carries the same weight. The tables contain simulated outcomes. They do not estimate the probability of detecting a brain response in a person.

## Figure 3 · Filter choice under motion

[Standardized responses](../results/revision/repeat_filter.csv) give one row per head and motion speed in mm/s RMS. At 16 bits, we replayed a 10% increase in local blood echo power on 32 paired half-second clips per condition. The standardized response `d` divides the mean paired power change by the standard deviation of baseline power across clips. It can be negative.

Each bar shows `taper_d` minus `adaptive_d`. A positive value favors the tapered high-pass filter over the adaptive singular value decomposition filter. Fifteen heads switched from a positive difference at 0.30 mm/s to a negative one at 1.00 mm/s. The vertical scales differ between panels.

## Figure 4 · Detection by stage

[Five-second detection rates](../results/detection/blood_reference.csv) give one row per head and imposed increase in echo power. A `dose_pct` of 100 doubles power at the four central sites. At zero, positive calls are false alarms. Each rate is a fraction from 0 to 1. The plot shows the mean across heads as a percentage.

| Column | Signal available to the detector |
| --- | --- |
| `direct` | Four central blood signals before spatial mixing or filtering |
| `direct_taper` | The same four signals after tapered high-pass filtering |
| `mixed_taper` | All 16 blood sources projected through the acoustic model and filtered at the four central outputs |
| `receiver_taper` | Complete 16-bit receiver at 0.30 mm/s, including tissue, background echoes and electronic noise |

The first three columns use internal simulation signals. These controls help identify where sensitivity is lost. The curves use 60 half-second clips per head. The horizontal axis is linear up to 10% and logarithmic above it.

## Figure 5 · Movement and spatial selectivity

[Receiver rates](../results/isolation/rates.csv) give one row per condition, head, method and intervention. Panel A uses `up` with `null`. Panel B uses `mid` with `target100`. The rows also include the controls for these comparisons.

| Condition | Motion during baseline and response in mm/s RMS |
| --- | --- |
| `low`, `mid`, `high` | Both intervals at 0.30, 0.45 or 1.00 respectively |
| `up`, `down` | 0.30 → 0.45 or 0.45 → 0.30 |
| `surge`, `fall` | 0.30 → 1.00 or 1.00 → 0.30 |
| `shift_` prefix | Same speeds as the named condition, with a 0.10 mm axial offset applied to the background echo after calibration in H1–H4 |
| `six_seconds` | Both intervals at 0.30, with an extra second for uncalibrated methods |

The original receiver (`band`) uses the 12–24 Hz band. The other paths apply a spatial inverse (`spatial`), four-mode echo rejection (`calibrated`) or calibration followed by the inverse (`both`). Calibration uses two separate half-second recordings per placement.

The `null` intervention keeps blood scattering unchanged. The `target10`, `target100` and `target400` interventions increase local echo power by 10%, 100% and 400%. The `neighbor100` intervention doubles power at four nearby sites while the target stays unchanged.

Each five-second trial compares five baseline and five response clips drawn from 30 distinct realizations per head and speed. The test calls an increase if at most five of 252 balanced assignments produce an equal or larger contrast. The six-second control uses six clips per interval and a cutoff of 21 of 924 assignments. Both Figures 4 and 5 use 4,096 overlapping groupings per head. The `hits_in_three_disjoint` column counts positive calls on three nonoverlapping trials from the same pool. It is blank for the six-second control.

[Transfer diagnostics](../results/isolation/transfer.csv) describe the same four receivers. Under equal independent blood-source powers, `target_fraction` gives the expected fraction of reconstructed blood power contributed by the central sites. The `target_per_noise` column gives target power gain per unit white-noise gain relative to the original receiver in the same head. These diagnostics use the known simulation response only after the receiver weights are fixed.
