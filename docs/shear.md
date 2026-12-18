# Does shear in bone affect the receiver comparison?

The 20 head simulations use a fluid approximation. This separate calculation asks how much one receiver result depends on that choice. In each pair we change only the shear speed of an idealized bone layer. We keep the array, longitudinal speed, scatterers, motion, electronics and test assignments fixed. We refit calibration from separate recordings in each arm.

## Motion without a blood change

The numbers below are percentages of positive decisions when motion rises from 0.30 to 0.45 mm/s. The two rates in each cell show the baseline and calibrated receivers. Calibration costs an extra second before the five-second measurement. Its benefit is the reduction in false calls, in percentage points. The last column gives the change in benefit when we enable shear.

| Plate and target | Fluid | Elastic | Change in benefit, points (95% interval) |
|---|---:|---:|---:|
| 1.5 mm, centered | 15.78 → 4.93 | 18.80 → 6.16 | +1.79 (−7.80 to +11.38) |
| 1.5 mm, offset | 49.82 → 7.64 | 49.22 → 13.86 | −6.82 (−27.51 to +13.88) |
| 4 mm, centered | 0.04 → 0.16 | 0.10 → 0.31 | −0.09 (−0.67 to +0.50) |
| 4 mm, offset | 12.95 → 1.25 | 2.81 → 0.50 | −9.39 (−20.25 to +1.48) |
| 4 mm, offset, selected repeat | 10.31 → 0.03 | 2.50 → 1.13 | −8.91 (−15.84 to −1.98) |

All four initial intervals included zero. Both offset cases crossed our five-point screen for investigation. We selected the largest estimated change and repeated that case on a finer grid with 12 new blocks. Most of the difference in the repeat came from the uncalibrated receiver. Both models estimated a reduction with calibration. Its magnitude in the elastic arm remains uncertain. The interval for the difference allows changes smaller than five points.

The four initial conditions used six independent simulation blocks each. A block contains its own one-second calibration and 16 independent half-second clip realizations. We resampled 4,096 groups of ten distinct clips within each block. Each decision compares five baseline and five response clips. We paired the models within each block and computed approximate 95% Student t intervals over block differences. The intervals describe simulation variability for a fixed geometry, tissue pattern and receiver delay error. Resampling clips supplies no additional subjects.

The low false-call rate for the centered 4 mm case does not establish sensitivity. At steady motion, doubling the local echo power in that case produced positive decisions in only 1.82–2.35% of trials for the baseline and calibrated receivers. This is close to the nominal 1.98% false-alarm rate. The detector tests increases only. Motion can also decrease measured power.

## Reproduce the comparison

Install the package using the [setup instructions](../README.md). The first three commands use [saved synthetic clip scores](../results/shear/clips.csv). The fourth regenerates both broadband fields, both calibrations and all paired signals for the first centered thin-plate block.

```sh
python examples/shear_check.py
python examples/shear_check.py --condition steady
python examples/shear_check.py --condition doubling
python examples/shear_check.py --replay one
```

The [example](../examples/shear_check.py) also accepts `--replay all` for the full study. It runs serially and checks each block against the saved rates within one assignment in 4,096. Floating-point differences can affect digitization. The simulator uses a fixed random seed for the tissue pattern. This test requires no scans, external wave solver or GPU.

The CSV contains one row per model, target, block, clip and condition. The four numeric score columns are filtered power for the baseline, spatial inverse, calibrated and combined receivers. Conditions are unchanged blood at steady motion, doubled local blood echo power at steady motion, and increased motion with unchanged blood. A block number identifies a shared set of random draws across paired conditions. Three series are included.

- `primary` uses an 8 mm probe-to-bone gap. The target is 30 mm deep, centered or displaced laterally by 6 and 3.75 mm along the two array axes.
- `fine` repeats the selected 4 mm offset condition. The lateral period increases from 144 to 216 mm, the time record from 96 to 128 µs and the angular sampling from 1,024 to 4,096 intervals. The physical sample spacing is unchanged.
- `gap` uses a 10 mm gap for centered targets with the first four primary blocks. This moves a different reflected pulse into the measurement window. For the thin elastic plate, calibrated false calls rose from 7.70% at 8 mm to 52.71% at 10 mm in those matched blocks. Parallel reflecting surfaces can exaggerate this effect. These two settings cannot establish a probe placement tolerance.

## Model and checks

The [plate model](../src/twsim/shear.py) solves continuity of normal displacement and traction at each face, with zero shear traction at fluid contacts. For each frequency it integrates the complex reflected and transmitted waves over two transverse spatial frequencies. It accounts for square 2 mm elements on a 2.25 mm pitch, repeated reflection between the plate and the backing, and the reciprocal point-source response averaged over each receiving element. The incident spectrum excludes evanescent waves and tapers at grazing incidence. Waves inside bone can be evanescent.

The surrounding fluid has density 1,000 kg/m³ and sound speed 1,540 m/s. Bone has density 1,900 kg/m³ and longitudinal speed 2,800 m/s. The shear speed is zero or 1,540 m/s. Velocity damping represents 26.6 dB/cm longitudinal bone loss at 2 MHz. The idealized backing has pressure reflection coefficient 0.60. The receiver samples incident pressure before reflection from the backing. Both arms use a Gaussian cosine. The CT simulation used a Gaussian sine. Both studies use a 2 MHz carrier, 0.35 µs envelope width and 697.5 kPa nominal pressure. The plate comparison fixes the digitizer range at ±200 kPa. The CT study sets it separately for each head. All test samples in the matched windows stayed below 8.2% of the rail.

The [numerical tests](../tests/test_shear.py) check energy conservation, agreement at normal incidence and reception against a separate aperture integral without bone. In the initial cases, changing shear altered the background waveform within the receive windows by 1.58–6.31% in relative L2 norm. Refining the calculation changed it by at most 0.095%. These percentages measure waveform differences.

An earlier, separate two-dimensional finite-difference calculation missed its 2 MHz plate criterion, with 0.541 dB maximum error against a 0.5 dB tolerance. The present calculation solves the planar boundary equations directly. It does not establish accuracy for curved skulls, heterogeneous anatomy or a physical headset.
