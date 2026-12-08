
import argparse
import random
import numpy as np
import torch
import csv
from tqdm import tqdm
from agent_dqn import Agent_DQN
from pathlib import Path

NUM_EPISODES = 100
WALL_COUNTS = [0, 1, 3, 5]
SEED = 595

# Load the pretrained CNN
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, required=True,
                    choices=[1000, 10000])
args = parser.parse_args()

# Locate the fine-tuned model
# Locate the fine-tuned model
model_path = Path(
    f"results/dynamic_walls/models/cnn_dynamic_walls_{args.episodes}.pth"
)

if not model_path.exists():
    raise FileNotFoundError(f"Model not found: {model_path}")

print(f"Loading fine-tuned model: {model_path}")

agent_args = argparse.Namespace(test=True, train=False)
agent = Agent_DQN(agent_args)

state_dict = torch.load(model_path, map_location=agent.device)
agent.model.load_state_dict(state_dict)
agent.model.eval()

results = []

for max_walls in WALL_COUNTS:

    print(f"\nTesting CNN fine-tuned for {args.episodes} episodes "
        f"with {max_walls} maximum walls")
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
        "training_episodes": args.episodes,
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
output_file = f"results/dynamic_walls/evaluations/cnn_finetuned_{args.episodes}_dynamic_walls_results.csv"

with open(output_file, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nFinal Results:")

for result in results:
    print(result)

print(f"\nResults saved to {output_file}")