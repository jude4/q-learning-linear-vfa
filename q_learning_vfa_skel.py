#!/usr/bin/env python
import torch
import torch.nn as nn
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
import json
import tqdm
import random


class CosineActivation(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        return torch.cos(x)


class Estimator(object):
    def __init__(self, state_dim=4, action_dim=2, hidden_dim=100, lr=0.0001, activation='cos'):

        if activation == 'cos':
            activation = CosineActivation()
        elif activation == 'sigmoid':
            activation = torch.nn.Sigmoid()
        elif activation == 'tanh':
            activation = torch.nn.Tanh()

        # -----------------------------------------------------------------------
        # TODO 1: Implement the estimator
        #
        # The model is a nn.Sequential with:
        #   - Layer 0: a Linear layer mapping state_dim -> hidden_dim (the random feature extractor)
        #   - Layer 1: the chosen activation function (cos / sigmoid / tanh)
        #   - Layer 2: a Linear layer mapping hidden_dim -> action_dim (one Q-value output per action)
        #
        # The first Linear layer acts as our random feature extractor x(s).
        # Its weights will be re-initialised in _initialize_weights_and_bias()
        # right after this block, which is why we set requires_grad=False on it —
        # we only want to LEARN the final linear layer (the "w" weights in the slides).
        # -----------------------------------------------------------------------
        self.criterion = torch.nn.MSELoss()

        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),   # layer 0 — random feature extractor (frozen)
            activation,                          # layer 1 — non-linearity
            nn.Linear(hidden_dim, action_dim),   # layer 2 — learned Q-value head
        )

        # Freeze the first layer so only the final linear layer is learned
        self.model[0].weight.requires_grad = False
        self.model[0].bias.requires_grad = False
        # -----------------------------------------------------------------------
        # END TODO 1
        # -----------------------------------------------------------------------

        self._initialize_weights_and_bias(state_dim, hidden_dim)

        # Only parameters with requires_grad=True (i.e. layer 2) will be updated
        self.optimizer = torch.optim.Adam(
            filter(lambda p: p.requires_grad, self.model.parameters()), lr=lr
        )

    def _initialize_weights_and_bias(self, state_dim=4, hidden_dim=100):
        # Re-initialise the random feature layer exactly as the slides specify:
        #   w_ij^k ~ sqrt(2 * gamma_k) * N(0,1)  — approximated here by varying std per row
        #   b_i^k  ~ Uniform(0, 2π)
        for i in range(state_dim):
            torch.nn.init.normal_(self.model[0].weight[i], mean=0, std=np.sqrt((i + 1) * 0.5))
        torch.nn.init.uniform_(self.model[0].bias, a=0, b=2 * np.pi)

    def update(self, state, y):
        """Run one SGD step. Returns the scalar loss value."""
        y_pred = self.model(torch.Tensor(state))
        loss = self.criterion(y_pred, torch.Tensor(y))
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict(self, state):
        """Forward pass with no gradient tracking — used for action selection."""
        with torch.no_grad():
            return self.model(torch.Tensor(state))


# -----------------------------------------------------------------------
# TODO 2: ε-Greedy action selection
#
# With probability ε  → pick a RANDOM action (exploration)
# With probability 1-ε → pick the action with the HIGHEST Q-value (exploitation)
#
# model.predict(state) returns a tensor of shape (action_dim,),
# e.g. [Q_left, Q_right].  torch.argmax gives the index of the max value.
# -----------------------------------------------------------------------
def select_action(state, epsilon, model):
    if random.random() < epsilon:
        # Explore: pick a random action
        action = env.action_space.sample()
    else:
        # Exploit: pick the action with the highest predicted Q-value
        q_values = model.predict(state)
        action = torch.argmax(q_values).item()
    return action
# -----------------------------------------------------------------------
# END TODO 2
# -----------------------------------------------------------------------


def q_learning(
    env,
    model,
    episodes,
    decay=False,
    gamma=0.9,
    epsilon=0.1,
    eps_decay=0.9,
):
    total_reward = []
    total_loss = []

    for episode in tqdm.tqdm(range(episodes)):
        state, _ = env.reset()

        done = False
        episode_reward = 0

        while not done:
            action = select_action(state, epsilon, model)

            step_res = env.step(action)
            next_state, reward, terminated, truncated, _ = step_res
            done = terminated or truncated
            episode_reward += reward

            # -------------------------------------------------------------------
            # TODO 3: Q-learning update (TD target)
            #
            # Step A — predict Q-values for the CURRENT state
            #   q_values shape: (action_dim,)  e.g. [Q_left, Q_right]
            #
            # Step B — if the episode just ended (done):
            #   The true value of the action we took is just `reward`
            #   (no future — the game is over).
            #   So we set q_values[action] = reward, then call model.update().
            #
            # Step C — if the episode is still going:
            #   The TD target for the action taken is:
            #       reward + gamma * max(Q(next_state))
            #   We predict Q for next_state, compute the target, set
            #   q_values[action] = TD target, then call model.update().
            #
            # model.update(state, q_values) does:
            #   - forward pass  →  predicted Q-values
            #   - MSE loss vs   →  target Q-values  (q_values tensor we built)
            #   - backward + SGD step
            # -------------------------------------------------------------------

            # Step A: predict Q-values for current state
            q_values = model.predict(state)
            q_values = q_values.clone()   # make a writable copy

            if done:
                # Step B: terminal state — no future rewards
                q_values[action] = reward

                loss = model.update(state, q_values.numpy())
                total_loss.append(loss)
                break

            # Step C: non-terminal — use TD target
            q_values_next = model.predict(next_state)
            q_values[action] = reward + gamma * torch.max(q_values_next).item()

            loss = model.update(state, q_values.numpy())
            total_loss.append(loss)
            # -------------------------------------------------------------------
            # END TODO 3
            # -------------------------------------------------------------------

            state = next_state

        # Decay epsilon after each episode
        if decay:
            epsilon = max(epsilon * eps_decay, 0.001)

        total_reward.append(episode_reward)

    return total_reward, total_loss


def moving_average_with_variance(data, window_size=50):
    """Calculate moving average and variance over the given window size."""
    if len(data) < window_size:
        return [], [], []

    indices = np.arange(window_size - 1, len(data))
    means = []
    upper_bounds = []
    lower_bounds = []

    for i in range(window_size - 1, len(data)):
        window = data[i - window_size + 1: i + 1]
        mean_val = np.mean(window)
        std_val = np.std(window)
        means.append(mean_val)
        upper_bounds.append(mean_val + std_val)
        lower_bounds.append(mean_val - std_val)

    return indices, means, [lower_bounds, upper_bounds]


if __name__ == '__main__':

    env = gym.make("CartPole-v1", max_episode_steps=100)
    env.reset(seed=42)

    spec = {
        'episodes': 1000,
        'gamma': 1.0,

        # ← change these to run each experiment
        'activation': 'cos',   # 'cos' | 'sigmoid' | 'tanh'
        'lr': 0.0003,              # try: 5e-4, 1e-3, 1e-4
        'epsilon': 0.1,            # try: 0.0, 0.1  (and decay below)
        'decay': False             # True  → ε decays from 0.1 → 0.001
    }

    estimator = Estimator(
        state_dim=env.observation_space.shape[0],
        action_dim=env.action_space.n,
        hidden_dim=100,
        lr=spec['lr'],
        activation=spec['activation'],
    )

    reward, total_loss = q_learning(
        env,
        estimator,
        spec['episodes'],
        gamma=spec['gamma'],
        epsilon=spec['epsilon'],
        decay=spec['decay'],
    )

    import os
    os.makedirs('dumps', exist_ok=True)
    spec_str = '_'.join([f'{k}={v}' for k, v in spec.items()])

    with open(f'dumps/experiment_{spec_str}.json', 'wt') as f:
        json.dump({'reward': reward, 'total_loss': total_loss, 'spec': spec}, f)

    env.close()

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=False)

    print(f"Reward length: {len(reward)}")
    print(f"Loss length:   {len(total_loss)}")

    x_reward, reward_mean, reward_var = moving_average_with_variance(np.array(reward), window_size=50)
    ax1.plot(x_reward, reward_mean, color='blue', label='Moving Avg (50 episodes)')
    ax1.fill_between(x_reward, reward_var[0], reward_var[1], alpha=0.3, color='blue')
    ax1.set_ylabel('Total Reward')
    ax1.set_title('Moving Average of Total Reward with Variance')
    reward_tick = max((max(reward) - min(reward)) / 40, 1)
    ax1.yaxis.set_major_locator(plt.MultipleLocator(reward_tick))
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    x_loss, loss_mean, loss_var = moving_average_with_variance(np.array(total_loss), window_size=500)
    ax2.plot(x_loss, loss_mean, color='red', label='Moving Avg (500 steps)')
    ax2.fill_between(x_loss, loss_var[0], loss_var[1], alpha=0.3, color='red')
    loss_tick = max((max(total_loss) - min(total_loss)) / 40, 1e-6)
    ax2.set_xlabel('Steps')
    ax2.set_ylabel('Total Loss')
    ax2.set_title('Moving Average of Total Loss with Variance')
    ax2.yaxis.set_major_locator(plt.MultipleLocator(loss_tick))
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(f'dumps/experiment_{spec_str}.png', dpi=150)
    plt.show()
