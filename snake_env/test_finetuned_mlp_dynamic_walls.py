
import random
import csv
import numpy as np
import torch
from tqdm import tqdm
from mlp import SnakeEnv, DQNAgent
import argparse

NUM_EPISODES = 100
WALL_COUNTS = [0, 1, 3, 5]
parser = argparse.ArgumentParser()
parser.add_argument("--episodes", type=int, required=True,
                    choices=[1000, 10000])
args = parser.parse_args()
TRAINING_EPISODES = [args.episodes]
SEED = 595
MAX_STEPS = 751

results = []

for training_episodes in TRAINING_EPISODES:

    model_path = f"results/dynamic_walls/models/mlp_dynamic_walls_{training_episodes}_final.pth"

    print(f"\nLoading model: {model_path}")

    # Load pretrained weights
    state_dict = torch.load(model_path, map_location="cpu")

    # Automatically detect the model's input dimension
    in_dim = state_dict["net.0.weight"].shape[1]

    print(f"Input features: {in_dim}")

    env = SnakeEnv(extended=(in_dim == 14))
    agent = DQNAgent(in_dim=in_dim)

    agent.q.load_state_dict(state_dict)
    agent.q.eval()

    for max_walls in WALL_COUNTS:

        print(f"\nTesting MLP fine-tuned for {training_episodes} episodes "
            f"with {max_walls} maximum walls")

        scores = []
        rewards = []

        for episode in tqdm(range(NUM_EPISODES)):

            # Same episode seeds as CNN testing
            random.seed(SEED + episode)
            np.random.seed(SEED + episode)
            torch.manual_seed(SEED + episode)

            state = env.reset()
            env.max_walls = max_walls

            episode_reward = 0.0

            for step in range(MAX_STEPS):

                action = agent.act(state, greedy=True)

                state, reward, done = env.step(action)

                episode_reward += reward

                if done:
                    break

            score = env.snake_length - 1

            scores.append(score)
            rewards.append(episode_reward)

        result = {
            "model": "MLP",
            "seed": 2,
            "training_episodes": training_episodes,
            "input_features": in_dim,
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

# Calculate performance decrease for each model
for training_episodes in TRAINING_EPISODES:

    baseline = next(
        r["mean_score"] for r in results
        if r["training_episodes"] == training_episodes
        and r["max_walls"] == 0
    )

    for result in results:

        if result["training_episodes"] == training_episodes:

            result["percent_decrease"] = (
                (baseline - result["mean_score"]) / baseline * 100
                if baseline > 0 else float("nan")
            )

# Save results
output_file = f"results/dynamic_walls/evaluations/mlp_finetuned_{args.episodes}_dynamic_walls_results.csv"

with open(output_file, "w", newline="") as f:

    writer = csv.DictWriter(f, fieldnames=results[0].keys())
    writer.writeheader()
    writer.writerows(results)

print("\nFinal Results:")

for result in results:
    print(result)

print(f"\nResults saved to {output_file}")