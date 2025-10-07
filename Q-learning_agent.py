
import os
import argparse
import time
import random
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym

def choose_action(state, q_table, epsilon, env):
    if random.random() < epsilon:
        return env.action_space.sample()
    else:
        return int(np.argmax(q_table[state]))

def test_agent(q_table, num_episodes=1000, render=False, is_slippery=True):
    env_test = gym.make("FrozenLake-v1", is_slippery=is_slippery, render_mode=None if not render else "human")
    wins = 0
    total_rewards = []
    for episode in range(num_episodes):
        state, _ = env_test.reset()
        total_reward = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = int(np.argmax(q_table[state]))
            state, reward, terminated, truncated, _ = env_test.step(action)
            total_reward += reward
            if render and episode < 3:
                env_test.render()
                time.sleep(0.5)
        total_rewards.append(total_reward)
        if total_reward > 0:
            wins += 1
    env_test.close()
    return wins / num_episodes, np.mean(total_rewards)

def test_random_agent(env, num_episodes=1000):
    wins = 0
    rewards = []
    for _ in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = env.action_space.sample()
            state, reward, terminated, truncated, _ = env.step(action)
            total_reward += reward
        rewards.append(total_reward)
        if total_reward > 0:
            wins += 1
    return wins / num_episodes, np.mean(rewards)

def train(args):
    # create outputs folder
    outdir = os.path.join("practical2", "outputs")
    os.makedirs(outdir, exist_ok=True)

    # seed
    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)

    # create environment
    env = gym.make("FrozenLake-v1", is_slippery=args.is_slippery, render_mode=None)

    q_table = np.zeros([env.observation_space.n, env.action_space.n])

    learning_rate = args.learning_rate
    discount_factor = args.discount_factor
    epsilon = args.epsilon
    epsilon_decay = args.epsilon_decay
    min_epsilon = args.min_epsilon

    num_episodes = args.num_episodes
    rewards_per_episode = []

    print("Starting Q-learning training...")
    for episode in range(num_episodes):
        state, _ = env.reset()
        total_reward = 0
        terminated = False
        truncated = False

        while not (terminated or truncated):
            action = choose_action(state, q_table, epsilon, env)
            next_state, reward, terminated, truncated, _ = env.step(action)

            current_q = q_table[state, action]
            if terminated or truncated:
                max_future_q = 0
            else:
                max_future_q = np.max(q_table[next_state])

            target_q = reward + discount_factor * max_future_q
            error = target_q - current_q
            new_q = current_q + learning_rate * error
            q_table[state, action] = new_q

            state = next_state
            total_reward += reward

        rewards_per_episode.append(total_reward)
        epsilon = max(min_epsilon, epsilon * epsilon_decay)

        if (episode + 1) % args.log_interval == 0:
            avg_reward = np.mean(rewards_per_episode[-100:])
            print(f"Episode {episode+1}/{num_episodes}, AvgReward(last100)={avg_reward:.3f}, Epsilon={epsilon:.3f}")

    print("Training completed!")

    # Save Q-table
    np.save(os.path.join(outdir, "q_table.npy"), q_table)

    # Plot learning curve + Q-table
    plt.figure(figsize=(12, 4))

    # Rewards plot
    plt.subplot(1, 2, 1)
    plt.plot(rewards_per_episode, alpha=0.3, label='Episode Reward')
    # moving avg
    window_size = 100
    moving_avg = [np.mean(rewards_per_episode[max(0, i-window_size):i+1]) for i in range(len(rewards_per_episode))]
    plt.plot(moving_avg, label='Moving Average', linewidth=2)
    plt.xlabel('Episode')
    plt.ylabel('Reward')
    plt.title('Q-Learning Training Progress')
    plt.legend()

    # Q-table heatmap
    plt.subplot(1, 2, 2)
    plt.imshow(q_table, aspect='auto')
    plt.xlabel('Actions (0:Left,1:Down,2:Right,3:Up)')
    plt.ylabel('States')
    plt.title('Final Q-Table Values')
    plt.colorbar()

    plt.tight_layout()
    plt.savefig(os.path.join(outdir, "training_and_qtable.png"))
    plt.close()

    # Test trained agent
    success_rate, avg_reward = test_agent(q_table, num_episodes=args.test_episodes, render=False, is_slippery=args.is_slippery)
    print(f"\nQ-Learning Agent Results ({args.test_episodes} episodes):")
    print(f"Success Rate: {success_rate:.1%}")
    print(f"Average Reward: {avg_reward:.4f}")

    # Random baseline (use same env settings)
    random_success, random_avg = test_random_agent(env, num_episodes=args.test_episodes)
    print(f"\nRandom Agent Results ({args.test_episodes} episodes):")
    print(f"Success Rate (random): {random_success:.1%}")
    print(f"Average Reward (random): {random_avg:.4f}")

    improvement = (success_rate / random_success) if random_success > 0 else float('inf')
    print(f"\nImprovement: {improvement:.1f}x better than random baseline")

    # Save summary
    summary = {
        "success_rate": float(success_rate),
        "avg_reward": float(avg_reward),
        "random_success": float(random_success),
        "random_avg": float(random_avg),
        "improvement": float(improvement)
    }
    import json
    with open(os.path.join(outdir, "results_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    env.close()

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_episodes", type=int, default=10000)
    parser.add_argument("--learning_rate", type=float, default=0.1)
    parser.add_argument("--discount_factor", type=float, default=0.99)
    parser.add_argument("--epsilon", type=float, default=1.0)
    parser.add_argument("--epsilon_decay", type=float, default=0.995)
    parser.add_argument("--min_epsilon", type=float, default=0.01)
    parser.add_argument("--test_episodes", type=int, default=1000)
    parser.add_argument("--log_interval", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--is_slippery", type=bool, default=True,
                        help="Set to False for deterministic FrozenLake (easier).")
    args = parser.parse_args()
    train(args)

