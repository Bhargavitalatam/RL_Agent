# Double Pendulum RL Agent

### Environment Design
The environment is built using `pymunk` for physics simulation and `gymnasium` for the RL interface. It consists of a cart constrained to a horizontal track, with two poles connected in series.
- **Physics Engine:** `pymunk.Space` with gravity set to (0, 900).
- **Physical Bodies:** 
  - A cart (box shape) attached to a `GrooveJoint` for linear movement.
  - Two poles (segment shapes) connected via `PivotJoint` objects.
- **Interactions:** Step size is fixed at 1/60s.

### Reward Function Design
We provide two distinct reward structures to facilitate learning:

#### 1. Baseline Reward
Purely based on reaching the goal state (upright).
- **Formula:** `reward = cos(theta1) + cos(theta2)`
- **Rationale:** Encourages vertical alignment of both poles. Max reward of 2.0 when both are upright.

#### 2. Shaped Reward
Provides more granular feedback to speed up convergence and improve stability.
- **Upright Bonus:** `cos(theta1) + cos(theta2)` (core objective).
- **Center Penalty:** `- abs(cart_x_normalized) * 0.1` (keeps cart centered).
- **Velocity Penalty:** `- (abs(omega1) + abs(omega2)) * 0.01` (dampens oscillations).
- **Action Penalty:** `- (action**2) * 0.001` (promotes smooth movements).
- **Termination Penalty:** `- 10.0` (penalizes falling).

### How to Run
#### 1. Build the Docker Image
```bash
docker-compose build
```

#### 2. Train the Agent
```bash
docker-compose run train python3 train.py --reward_type shaped --timesteps 50000 --save_path models/my_model.zip
```

#### 3. Evaluate the Agent
```bash
docker-compose run evaluate python3 evaluate.py --model_path models/my_model.zip --render --save_gif
```

#### 4. Compare Results
```bash
docker-compose run app python3 plot_results.py
```
Check `reward_comparison.png` for the learning curves.

