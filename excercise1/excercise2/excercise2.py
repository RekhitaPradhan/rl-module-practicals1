import gymnasium as gym

# Create the environment (no rendering for faster execution)
env = gym.make("FrozenLake-v1", render_mode=None)

num_episodes = 1000
rewards_per_episode = []

for episode in range(num_episodes):
    # Reset environment for each episode
    observation, info = env.reset()
    terminated, truncated = False, False
    episode_reward = 0

    while not terminated and not truncated:
        # Take a random action
        action = env.action_space.sample()

        # Apply the action
        next_observation, reward, terminated, truncated, info = env.step(action)

        # Update reward
        episode_reward += reward
        observation = next_observation

    # Store total reward of this episode
    rewards_per_episode.append(episode_reward)

# Calculate average reward (success rate)
average_reward = sum(rewards_per_episode) / num_episodes
print(f"Average reward over {num_episodes} episodes: {average_reward:.4f}")

# Close the environment
env.close()
