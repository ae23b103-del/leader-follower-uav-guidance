# Leader-Follower UAV Guidance and Control

A 2D longitudinal simulation of a leader-follower UAV system using PID-based guidance and delayed state feedback.

## Features
- 2D longitudinal UAV dynamics
- PID-based follower guidance
- Gravity and aerodynamic drag compensation
- Quadratic drag model
- Fourth-order Runge-Kutta (RK4) integration
- Delayed leader-state feedback
- Thrust and pitch constraints
- Animated visualization of leader-follower tracking

## Requirements
- Python 3
- NumPy
- Matplotlib
- Pillow

## Installation
pip install -r requirements.txt

## Run
python3 simulation.py

The animation is saved to outputs/drone_follow.gif.

## Simulation Preview
![Leader-Follower UAV Simulation](outputs/drone_follow.gif)
