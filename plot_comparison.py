import os
import json
import numpy as np
import matplotlib.pyplot as plt

def moving_average(data, window_size=50):
    if len(data) < window_size:
        return np.array([])
    return np.convolve(data, np.ones(window_size)/window_size, mode='valid')

def find_json_files(directory):
    json_files = []
    for root, dirs, files in os.walk(directory):
        for file in files:
            if file.endswith('.json'):
                json_files.append(os.path.join(root, file))
    return json_files

def plot_all_experiments(dumps_dir):
    json_files = find_json_files(dumps_dir)
    
    if not json_files:
        print(f"No JSON files found in {dumps_dir}")
        return

    plt.figure(figsize=(12, 7))
    
    for file_path in json_files:
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                
            rewards = data.get('reward', [])
            spec = data.get('spec', {})
            
            if not rewards:
                continue

            # Create a label from relevant spec fields
            activation = spec.get('activation', 'unknown')
            lr = spec.get('lr', 'unknown')
            eps = spec.get('epsilon', 'unknown')
            decay = 'decay' if spec.get('decay') else 'nodecay'
            
            label = f"{activation} | lr={lr} | eps={eps} | {decay}"
            
            # Use the filename for label if spec is missing
            if activation == 'unknown':
                label = os.path.basename(file_path)

            mv_avg = moving_average(rewards, window_size=50)
            x_axis = np.arange(len(mv_avg)) + 49 # offset for moving average window
            
            plt.plot(x_axis, mv_avg, label=label, alpha=0.8)
            
        except Exception as e:
            print(f"Error processing {file_path}: {e}")

    plt.title('Reward Comparison Across All Experiments (Moving Average n=50)')
    plt.xlabel('Episodes')
    plt.ylabel('Total Reward')
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize='small')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    save_path = os.path.join(dumps_dir, 'comparison_results.png')
    plt.savefig(save_path, dpi=200)
    print(f"Comparison plot saved to: {save_path}")

if __name__ == '__main__':
    dumps_path = 'dumps'
    plot_all_experiments(dumps_path)
