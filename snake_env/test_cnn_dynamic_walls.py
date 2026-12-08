
import argparse
import random
import numpy as np
import torch
import csv
from tqdm import tqdm
from agent_dqn import Agent_DQN

NUM_EPISODES = 100
WALL_COUNTS = [0, 1, 3, 5]
SEED = 595

# Load the pretrained CNN
args = argparse.Namespace(test=True, train=False)
agent = Agent_DQN(args)

results = []

for max_walls in WALL_COUNTS:

    print(f"\nTesting CNN with {max_walls} maximum walls")

    scores = []
    rewards = []

    for episode in tqdm(range(NUM_EPISODES)):

        # Use consistent episode seeds across configurations
        random.seed(SEED + episode)
        np.random.seed(SEED + episode)
        torch.manual_seed(SEED + episode)

        # Reset environment and enable dynamic walls
        agent.reset()
        agent.max_walls = max_walls

        state = agent.make_board()
        agent.init_game_setting()
        episode_reward = 0.0
        steps = 0

        while True:

            action = agent.make_action(state, test=True)

            agent._apply_action(action)
            agent.process()

            reward = agent._calculate_reward()
            episode_reward += reward

            terminated = agent.game_over
            truncated = steps >= agent.truncated_step

            if terminated or truncated:
                break

            state = agent.make_board()
            steps += 1

        score = agent.snake_length - 1

        scores.append(score)
        rewards.append(episode_reward)

    result = {
        "model": "CNN",
        "max_walls": max_walls,
        "episodes": NUM_EPISODES,
        "mean_score": np.mean(scores),
        "median_score": np.median(scores),
        "max_score": np.max(scores),
        "std_score": np.std(scores),
        "mean_reward": np.mean(rewards)
    }

    results.append(result)

    print(f"Average fruit eaten: {np.mean(scores):.2f}")
    print(f"Median fruit eaten: {np.median(scores):.2f}")
    print(f"Maximum fruit eaten: {np.max(scores)}")
    print(f"Standard deviation: {np.std(scores):.2f}")
    print(f"Average reward: {np.mean(rewards):.2f}")

# Calculate performance decrease relative to baseline
baseline = results[0]["mean_score"]

for result in results:
    result["percent_decrease"] = (
        (baseline - result["mean_score"]) / baseline * 100
        if baseline > 0 else float("nan")
    )

# Save results
# Save results
output_file = "results/dynamic_walls/evaluations/cnn_dynamic_walls_results.csv"

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nFinal Results:")

for result in results:
    print(result)

print(f"\nResults saved to {output_file}")
