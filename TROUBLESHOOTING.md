# Troubleshooting & FAQ

This document covers common issues and questions encountered when developing and training the Double Pendulum RL agent.

## 🧠 Training Issues

### My agent isn't learning at all (reward stays flat/goes down).

Reinforcement learning can be sensitive to setup. If performance isn't improving, consider:
1. **Reward Function Balances**: Ensure that your negative penalties (action, velocity, center) are not so large that they completely overshadow the positive reward for being upright.
2. **State Observability**: Verify that the observation space includes all necessary physical state variables, particularly positions and velocities. Without velocities, the system state is incomplete.
3. **Observation Normalization**: If your observation values have vastly different scales, consider normalizing them to a standard range (e.g., [-1, 1]) to help the neural network converge more effectively.
4. **Hyperparameter Tuning**: While PPO is stable, adjusting the learning rate, ent_coef (entropy coefficient), or batch size can sometimes unlock better performance for specific environments.

## ⚙️ Physics Simulation Issues

### The simulation is "exploding" or behaving erratically.

Physics engines require precision. If you see erratic behavior:
1. **Timestep Precision**: Ensure the `space.step(dt)` call uses a fixed, small timestep. `1/60` (60Hz) is the recommended standard for stability.
2. **Physical Properties**: Check the mass and moment of inertia of your bodies. Extremely small or zero inertia can cause numerical instability.
3. **Joint Configuration**: Verify that your `PivotJoint` and `GrooveJoint` anchors are correctly positioned in the local coordinate systems of the bodies they connect.

## 🏆 Reward Engineering

### What is the difference between Baseline and Shaped rewards?

- **Baseline Reward**: Only provides feedback based on the ultimate goal (e.g., alignment with the vertical axis). This is often "sparse," making it difficult for the agent to find the initial success needed to start learning.
- **Shaped Reward**: Introduces "hints" through additional reward terms. By penalizing high energy usage or excessive oscillations, we guide the agent toward a more stable and efficient solution much faster.

## 🎥 Recording Results

### How do I save a GIF of the evaluation sessions?

The `evaluate.py` script includes built-in support for capturing frames. Run the following command:
```bash
python evaluate.py --model_path models/your_model.zip --save_gif --gif_name simulation.gif
```
*Note: This requires the `imageio` package, which is included in `requirements.txt`.*
