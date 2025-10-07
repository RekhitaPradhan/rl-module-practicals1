import gymnasium as gym
import numpy as np
import matplotlib.pyplot as plt
import time
import random

# Environment
env = gym.make("FrozenLake-v1", is_slippery=True)  # stochastic version
num_states = env.observation_space.n
num_actions = env.action_space.n

# Q-table
q_table = np.zeros((num_states, num_actions))

# Q-learning hyperparameters
learning_rate = 0.1     # α
discount_factor = 0.99  # γ
epsilon = 1.0           # ε - start with full exploration
epsilon_decay = 0.995   # reduce exploration gradually
min_epsilon = 0.01
num_episodes = 10000

# Tracking rewards
rewards_per_episode = []

def choose_action(state, q_table, epsilon):
    """Epsilon-greedy action selection"""
    if random.random() < epsilon:
        return env.action_space.sample()  # explore
    else:
        return np.argmax(q_table[state])  # exploit

print("Starting Q-learning training...")

for episode in range(num_episodes):
    state, info = env.reset()
    total_reward = 0
    terminated, truncated = False, False

    while not terminated and not truncated:
        action = choose_action(state, q_table, epsilon)
        next_state, reward, terminated, truncated, info = env.step(action)

        # Q-learning update
        current_q = q_table[state, action]
        max_future_q = 0 if terminated else np.max(q_table[next_state])
        target_q = reward + discount_factor * max_future_q
        new_q = current_q + learning_rate * (target_q - current_q)
        q_table[state, action] = new_q

        state = next_state
        total_reward += reward

    rewards_per_episode.append(total_reward)

    # Decay epsilon
    epsilon = max(min_epsilon, epsilon * epsilon_decay)

    # Progress report
    if (episode + 1) % 1000 == 0:
        avg_reward = np.mean(rewards_per_episode[-100:])
        print(f"Episode {episode+1}/{num_episodes}, Avg Reward (last 100): {avg_reward:.3f}, Epsilon: {epsilon:.3f}")

print("Training completed!")

# Plot learning progress
plt.figure(figsize=(12, 4))

# Rewards over episodes
plt.subplot(1, 2, 1)
plt.plot(rewards_per_episode, alpha=0.3, label="Episode Reward")
window = 100
moving_avg = [np.mean(rewards_per_episode[max(0, i-window):i+1]) for i in range(len(rewards_per_episode))]
plt.plot(moving_avg, label="Moving Avg (100)", linewidth=2)
plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("Training Rewards")
plt.legend()

# Q-table heatmap
plt.subplot(1, 2, 2)
plt.imshow(q_table, cmap="viridis", aspect="auto")
plt.xlabel("Actions (0=Left,1=Down,2=Right,3=Up)")
plt.ylabel("States")
plt.title("Final Q-Table")
plt.colorbar()

plt.tight_layout()
plt.show()

# Test the trained agent
def test_agent(q_table, num_episodes=1000, render=False):
    test_env = gym.make("FrozenLake-v1", render_mode="human" if render else None)
    wins, total_rewards = 0, []

    for _ in range(num_episodes):
        state, info = test_env.reset()
        total_reward, terminated, truncated = 0, False, False

        while not terminated and not truncated:
            action = np.argmax(q_table[state])  # exploit only
            state, reward, terminated, truncated, info = test_env.step(action)
            total_reward += reward

        total_rewards.append(total_reward)
        if total_reward > 0:
            wins += 1

    test_env.close()
    return wins / num_episodes, np.mean(total_rewards)

success_rate, avg_reward = test_agent(q_table, num_episodes=1000)
print(f"\nQ-Learning Agent Results (1000 test episodes):")
print(f"Success Rate: {success_rate:.1%}")
print(f"Average Reward: {avg_reward:.4f}")
print(f"Comparison to Random Agent (~6% success rate): {success_rate/0.06:.1f}x better")