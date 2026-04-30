"""Adaptive-sensing localization simulator.

Everything the demo needs except the CLI lives here: world / sensor
models, the particle filter, the image-processing pipeline, the
adaptive policy, and the simulation loop. Entry points are
sim.simulation.setup() and sim.simulation.simulate(); run.py wires
them up. The leaf data types (RobotState, Obstacle, Map) live in
sim.simulation and every other module pulls them from there.
"""
