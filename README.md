# 18-DOF Hexapod Robot MuJoCo Simulation

MuJoCo simulation of an 18-DOF hexapod robot (six legs, three joints each), developed as a final year design project at the National University of Sciences and Technology (NUST), Islamabad.

## Overview

The goal of this project is to design and simulate a hexapod robot from scratch before building the hardware. Each leg has three revolute joints (coxa, femur, tibia), giving 18 actuated degrees of freedom in total. The simulation is used to test the mechanical design, joint ranges, and locomotion before fabrication.

## Repository Structure

```
.
├── body_parts/       # Body component meshes
├── coxa_parts/       # Coxa (hip) link components
├── femur_parts/      # Femur link components
├── tibia_parts/      # Tibia link components
├── leg_shells/       # Leg shell meshes
├── scripts/          # Python scripts for loading and running the simulation
├── body.stl          # Body mesh
├── hip.stl           # Hip mesh
├── coxa.stl          # Coxa mesh
├── femur.stl         # Femur mesh
├── tibia.stl         # Tibia mesh
├── test.xml          # Minimal MuJoCo test scene
├── test_body.xml     # Body model test
└── test_leg.xml      # Single leg model test
```

## Requirements

- Python 3.9 or newer
- [MuJoCo](https://github.com/google-deepmind/mujoco) (`pip install mujoco`)
- NumPy (`pip install numpy`)

## Getting Started

Clone the repository:

```bash
git clone https://github.com/mominahaq/18-dof-hexapod-robot-mujoco-simulation.git
cd 18-dof-hexapod-robot-mujoco-simulation
```

Install the dependencies:

```bash
pip install mujoco numpy
```

View a model in the MuJoCo viewer:

```bash
python -m mujoco.viewer --mjcf=test_leg.xml
```

To run the scripts:

```bash
python scripts/[script_name].py
```


## Author

**Momina Haq**
Mechanical Engineering, NUST School of Mechanical and Manufacturing Engineering

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.
