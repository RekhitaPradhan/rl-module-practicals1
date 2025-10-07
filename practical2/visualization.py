# hyperparameter_experiments.py
import gymnasium as gym
import numpy as np
import random

# -------------------------------
# Helper: epsilon-greedy strategy
# -------------------------------
def choose_action(state, q_table, epsilon, env):
    if random.random() < epsilon:
        return env.action_space.sample()  # explore
    else:
        return np.argmax(q_table[state])  # exploit

# -------------------------------
# Train Q-learning agent
# -------------------------------
def train_qlearning(env, alpha, gamma, epsilon_decay, num_episodes=5000):
    num_states = env.observation_space.n
    num_actions = env.action_space.n
    q_table = np.zeros((num_states, num_actions))

    epsilon = 1.0
    min_epsilon = 0.01
    rewards_per_episode = []

    for _ in range(num_episodes):
        state, info = env.reset()
        total_reward = 0
        terminated, truncated = False, False

        while not terminated and not truncated:
            action = choose_action(state, q_table, epsilon, env)
            next_state, reward, terminated, truncated, info = env.step(action)

            # Q-learning update
            current_q = q_table[state, action]
            max_future_q = 0 if terminated else np.max(q_table[next_state])
            target_q = reward + gamma * max_future_q
            q_table[state, action] = current_q + alpha * (target_q - current_q)

            state = next_state
            total_reward += reward

        rewards_per_episode.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

    return q_table, rewards_per_episode

# -------------------------------
# Test trained agent
# -------------------------------
def test_agent(q_table, env, num_episodes=1000):
    wins, total_rewards = 0, []
    for _ in range(num_episodes):
        state, info = env.reset()
        total_reward, terminated, truncated = 0, False, False

        while not terminated and not truncated:
            action = np.argmax(q_table[state])  # exploit only
            state, reward, terminated, truncated, info = env.step(action)
            total_reward += reward

        total_rewards.append(total_reward)
        if total_reward > 0:
            wins += 1

    return wins / num_episodes, np.mean(total_rewards)

# -------------------------------
# Run experiments
# -------------------------------
if __name__ == "__main__":
    env_train = gym.make("FrozenLake-v1", is_slippery=True)
    env_test = gym.make("FrozenLake-v1", is_slippery=True)

    learning_rates = [0.01, 0.1, 0.5]
    discount_factors = [0.9, 0.99, 0.999]
    epsilon_decays = [0.99, 0.995, 0.999]

    print("=== Hyperparameter Experiments on FrozenLake ===\n")
    print(f"{'α (LR)':<8}{'γ (DF)':<8}{'ε-decay':<10}{'Success Rate':<15}{'Avg Reward'}")

    for alpha in learning_rates:
        for gamma in discount_factors:
            for eps_decay in epsilon_decays:
                q_table, rewards = train_qlearning(env_train, alpha, gamma, eps_decay, num_episodes=5000)
                success_rate, avg_reward = test_agent(q_table, env_test, num_episodes=1000)

                print(f"{alpha:<8}{gamma:<8}{eps_decay:<10}{success_rate*100:>10.1f}%{avg_reward:>12.3f}")

    env_train.close()
    env_test.close()
