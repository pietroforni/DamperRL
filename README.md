# DamperRL

**Can you damp a cart without putting an actuator on the track?** Mount a motor and an eccentric mass on the cart. Torque on the mass creates a horizontal reaction on the cart. Time that reaction against the cart's motion to draw energy out of the oscillation.

![Damping demo comparing motor off and learned torque from the same initial conditions](damping_demo/damping_schematic.gif)

The demo learns four gains for a torque law using sin(θ), angular velocity, cart displacement, and cart velocity. With a **±5 N·m** torque limit, it cuts RMS cart displacement by **73–74%** versus zero torque across three seeds and 33 held-out free decay starts.

Run with NumPy and Matplotlib installed:

```sh
python training.py --demo
```

[Physics and equations of motion](PHYSICS.md)
