# Simulating Ultrasound Brain Sensing Through the Human Skull

**An Open-Source Framework for Wearable BCI Design**

Can a probe at the temple distinguish a local change in blood scattering from the effects of movement? **twsim** is a research simulator for comparing ultrasound receivers under controlled conditions.

The model combines three-dimensional acoustic fields, moving scatterers, tissue echoes and electronics. A receiver can process the same simulated measurements with different filters. Each experiment specifies which sites change and which stay constant.

The study covers a small region behind the right temple. Its predictions depend on the acoustic and scattering models. Absolute sensitivity in people remains unvalidated.

## Study design

1. Replay identical analog signals at different digitizer resolutions and compare clutter filters.
2. Introduce known changes in blood echo power and measure five-second detection rates.
3. Change movement while holding scattering constant to measure false alarms.

The accompanying manuscript describes the assumptions, component checks and implications for headset design.
