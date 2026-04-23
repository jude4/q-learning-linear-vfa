import json
import os
import numpy as np

def analyze_dumps(dumps_dir):
    results = []
    files = [f for f in os.listdir(dumps_dir) if f.endswith('.json')]
    for f in files:
        path = os.path.join(dumps_dir, f)
        with open(path, 'r') as j:
            try:
                data = json.load(j)
                rewards = data.get('reward', [])
                spec = data.get('spec', {})
                if rewards:
                    results.append({
                        'file': f,
                        'avg_last_100': float(np.mean(rewards[-100:])),
                        'max': float(np.max(rewards)),
                        'activation': spec.get('activation'),
                        'lr': spec.get('lr'),
                        'epsilon': spec.get('epsilon'),
                        'decay': spec.get('decay')
                    })
            except Exception as e:
                pass
    return results

if __name__ == "__main__":
    dumps_path = 'dumps'
    analysis = analyze_dumps(dumps_path)
    # Sort by avg_last_100 descending
    analysis.sort(key=lambda x: x['avg_last_100'], reverse=True)
    print("| Avg Last 100 | Max Reward | Activation | LR | Epsilon | Decay | File |")
    print("|--------------|------------|------------|----|---------|-------|------|")
    for r in analysis:
        print(f"| {r['avg_last_100']:.2f} | {r['max']:.2f} | {r['activation']} | {r['lr']} | {r['epsilon']} | {r['decay']} | {r['file']} |")
