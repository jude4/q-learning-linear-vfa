# Q-Learning with Linear Value Function Approximation (VFA)

This repository contains a PyTorch implementation of Q-Learning with Linear Value Function Approximation. The agent is trained to solve the classic Reinforcement Learning environment **CartPole-v1** from the `gymnasium` library. 

This project explores using a random feature extractor combined with a learned linear layer head to approximate $Q$-values for continuous state spaces.

## Features

- **Custom Functional Approximator:** Implements an `Estimator` class that maps states to Q-values via a 2-layer Neural Network.
- **Random Feature Extractor:** The first Linear layer is frozen after generating random projections, acting purely as a nonlinear feature extractor while the last layer learns the values.
- **Support for multiple Non-Linearities:** Includes experiments with `cosine`, `sigmoid`, and `tanh` activation functions between features.
- **Experiment Tracking:** Automatically saves experiment run data, losses, rewards, configurations, and moving average plots into a local `dumps/` directory.

## Requirements

Ensure your Python environment (preferably 3.10+) has the following dependencies installed:

```bash
pip install torch numpy gymnasium matplotlib tqdm
```

## Running the Project

To start training the agent on CartPole, simply run the main script:

```bash
python q_learning_vfa_skel.py
```

### Configuration

You can change the training parameters at the bottom of `q_learning_vfa_skel.py` within the `spec` dictionary:

```python
spec = {
    'episodes': 1000,
    'gamma': 1.0,

    # Change these to run different experiments
    'activation': 'sigmoid',   # Options: 'cos', 'sigmoid', 'tanh'
    'lr': 0.0005,              
    'epsilon': 0.1,            
    'decay': False             # Set to True to decay epsilon over time
}
```

## Results & Visualization

After the script completes, it will automatically generate graphical plots comparing the **Total Reward** and **Total Loss** over episodes and steps (including variances and moving averages). 

Example output generated in the `dumps/` directory:
- `experiment_episodes=1000_gamma=1.0_activation=sigmoid_lr=0.0005_epsilon=0.1_decay=False.json`
- `experiment_episodes=1000_gamma=1.0_activation=sigmoid_lr=0.0005_epsilon=0.1_decay=False.png`

## Project Structure

```
.
├── dumps/                     # Output directory for results and plots
├── plot_experiment.py         # Utility script for deeper plot analysis
└── q_learning_vfa_skel.py     # Main RL loop, agent interaction, and estimator logic
```
