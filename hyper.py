import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import random

#  Q-learning trainer 
def q_learning(env, alpha, gamma, epsilon_decay, episodes=3000):
    q_table = np.zeros([env.observation_space.n, env.action_space.n])
    epsilon, rewards = 1.0, []

    for ep in range(episodes):
        state, _ = env.reset()
        done, total = False, 0

        while not done:
            # ε-greedy
            if random.random() < epsilon:
                action = env.action_space.sample()
            else:
                action = np.argmax(q_table[state])
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated

            # Q-update
            q_table[state, action] += alpha * (
                reward + gamma * np.max(q_table[next_state]) - q_table[state, action]
            )
            state, total = next_state, total + reward

        rewards.append(total)
        epsilon = max(0.01, epsilon * epsilon_decay)
    return rewards

# Run experiments
env = gym.make("FrozenLake-v1", is_slippery=True)
experiments = [
    {"alpha": 0.1, "gamma": 0.95, "epsilon_decay": 0.995},
    {"alpha": 0.5, "gamma": 0.95, "epsilon_decay": 0.995},
    {"alpha": 0.1, "gamma": 0.99, "epsilon_decay": 0.999},
]
results = {}

for params in experiments:
    rewards = q_learning(env, **params)
    moving_avg = np.convolve(rewards, np.ones(100)/100, mode="valid")
    label = f"α={params['alpha']}, γ={params['gamma']}, εdecay={params['epsilon_decay']}"
    results[label] = moving_avg
    print(f"{label} → Final Avg Reward: {moving_avg[-1]:.3f}")

# Plot comparison
plt.figure(figsize=(10,5))
for label, curve in results.items():
    plt.plot(curve, label=label)
plt.xlabel("Episodes")
plt.ylabel("Average Reward (100-ep MA)")
plt.title("Q-learning Hyperparameter Experiments")
plt.legend()
plt.show()