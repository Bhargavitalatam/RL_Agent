import pandas as pd
import matplotlib.pyplot as plt
import os
import glob

def plot_results(log_dir="logs/", output_file="reward_comparison.png"):
    # Find all monitor.csv files in the log directory
    # Expected naming: <reward_type>.monitor.csv
    monitor_files = glob.glob(os.path.join(log_dir, "*.monitor.csv"))
    
    if not monitor_files:
        print(f"No monitor files found in {log_dir}")
        return

    plt.figure(figsize=(10, 6))
    
    for file in monitor_files:
        # Load CSV, skip the header row which contains metadata
        df = pd.read_csv(file, skiprows=1)
        
        # Calculate cumulative timesteps (l is episode length)
        df['cumulative_timesteps'] = df['l'].cumsum()
        
        # Calculate rolling mean for smoother plotting
        window = 10
        df['rolling_reward'] = df['r'].rolling(window=window).mean()
        
        label = os.path.basename(file).replace(".monitor.csv", "").capitalize()
        plt.plot(df['cumulative_timesteps'], df['rolling_reward'], label=f"{label} Reward")

    plt.title("PPO Double Pendulum: Reward Comparison")
    plt.xlabel("Timesteps")
    plt.ylabel(f"Average Reward (Smoothing={window})")
    plt.legend()
    plt.grid(True)
    
    plt.savefig(output_file)
    print(f"Plot saved to {output_file}")
    plt.show()

if __name__ == "__main__":
    # Note: To see any data, you must first run:
    # python train.py --reward_type baseline --save_path models/baseline.zip
    # (Move/rename the log file to logs/baseline.monitor.csv)
    # Then run:
    # python train.py --reward_type shaped --save_path models/shaped.zip
    # (Move/rename the log file to logs/shaped.monitor.csv)
    plot_results()
