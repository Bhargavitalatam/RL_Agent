import argparse
import gymnasium as gym
from stable_baselines3 import PPO
from environment import DoublePendulumEnv
import time
import pygame

def evaluate():
    parser = argparse.ArgumentParser(description="Evaluate a trained PPO agent on Double Pendulum Environment")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model file")
    parser.add_argument("--render", action="store_true", default=True, help="Whether to render the environment")
    parser.add_argument("--save_gif", action="store_true", help="Save a GIF of the evaluation")
    parser.add_argument("--gif_name", type=str, default="evaluation.gif", help="Filename for the GIF")
    
    args = parser.parse_args()
    
    # Instantiate environment
    env = DoublePendulumEnv()
    
    # Load the trained agent
    print(f"Loading model from {args.model_path}...")
    model = PPO.load(args.model_path, env=env)
    
    # Run evaluation loop
    obs, info = env.reset()
    print("Starting evaluation loop...")
    
    frames = []
    
    try:
        for i in range(1000):
            # Predict action
            action, _states = model.predict(obs, deterministic=True)
            
            # Step environment
            obs, reward, terminated, truncated, info = env.step(action)
            
            # Render
            if args.render:
                env.render()
                if args.save_gif:
                    # Capture screen for GIF
                    frame = pygame.surfarray.array3d(env.window)
                    # Transpose from (W, H, C) to (H, W, C) for imageio
                    frame = frame.transpose([1, 0, 2])
                    frames.append(frame)
            
            if terminated or truncated:
                print(f"Episode finished at step {i}. Resetting...")
                obs, info = env.reset()
                # Stop capturing if we have enough for a GIF snippet
                if args.save_gif and len(frames) > 300:
                    break
                    
    except KeyboardInterrupt:
        print("Evaluation stopped by user.")
    except Exception as e:
        print(f"An error occurred: {e}")
    finally:
        if args.save_gif and frames:
            import imageio
            print(f"Saving GIF to {args.gif_name}...")
            imageio.mimsave(args.gif_name, frames, fps=60)
        
        print("Closing environment.")
        env.close()

if __name__ == "__main__":
    evaluate()
