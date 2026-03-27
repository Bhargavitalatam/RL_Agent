import argparse
import os
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import CheckpointCallback
from environment import DoublePendulumEnv

def train():
    parser = argparse.ArgumentParser(description="Train PPO agent on Double Pendulum Environment")
    parser.add_argument("--timesteps", type=int, default=200000, help="Total training timesteps")
    parser.add_argument("--reward_type", type=str, default="shaped", choices=["baseline", "shaped"], help="Type of reward function")
    parser.add_argument("--save_path", type=str, default="models/ppo_double_pendulum.zip", help="Path to save the trained model")
    
    args = parser.parse_args()
    
    # Ensure models directory exists
    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    
    # Instantiate environment
    env = DoublePendulumEnv(reward_type=args.reward_type)
    
    # Wrap environment for monitoring/logging
    log_dir = "./logs/"
    os.makedirs(log_dir, exist_ok=True)
    env = Monitor(env, log_dir)
    
    # Instantiate PPO agent
    model = PPO(
        "MlpPolicy",
        env,
        verbose=1,
        tensorboard_log="./tensorboard_logs/"
    )
    
    print(f"Starting training for {args.timesteps} timesteps with {args.reward_type} reward...")
    
    # Train the agent
    model.learn(total_timesteps=args.timesteps)
    
    # Save the final model
    model.save(args.save_path)
    print(f"Model saved to {args.save_path}")

if __name__ == "__main__":
    train()
