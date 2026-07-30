"""
Evaluate a trained 2048 model against the random-play baseline.

Plays greedy games (no exploration) with both players the project can deploy:

  - lookahead  : the trained agent, argmax [reward + gamma*V(afterstate)]
  - policy head: the distilled single-forward-pass player the browser runs

and prints them next to uniformly random play, so a checkpoint can be judged
without rerunning training.

Usage:
    python evaluate_model.py --model models/2048_cnn_model_final.keras --games 100
"""

import argparse
import collections
import random

import numpy as np

from game_engine import Game2048Engine
from trainer import CNNTrainer


def play_random_games(num_games: int) -> dict:
    """Uniformly random legal moves - the floor any trained model must clear."""
    scores, max_tiles = [], []

    for _ in range(num_games):
        game = Game2048Engine()
        while True:
            valid_moves = game.get_valid_moves()
            if not valid_moves:
                break
            game.move(random.choice(valid_moves))
        scores.append(game.get_score())
        max_tiles.append(game.get_max_tile())

    return summarize(scores, max_tiles)


def summarize(scores, max_tiles) -> dict:
    scores = np.array(scores)
    max_tiles = np.array(max_tiles)
    return {
        'mean_score': float(scores.mean()),
        'median_score': float(np.median(scores)),
        'mean_max_tile': float(max_tiles.mean()),
        'best_score': int(scores.max()),
        'best_max_tile': int(max_tiles.max()),
        'tile_distribution': dict(sorted(collections.Counter(max_tiles.tolist()).items())),
    }


def report(label: str, result: dict) -> None:
    print(f"{label}:")
    print(f"  mean score     {result['mean_score']:.0f}")
    print(f"  median score   {result['median_score']:.0f}")
    print(f"  mean max tile  {result['mean_max_tile']:.0f}")
    print(f"  best game      score {result['best_score']}, tile {result['best_max_tile']}")
    print(f"  max tiles      {result['tile_distribution']}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Evaluate a trained 2048 model')
    parser.add_argument('--model', '-m', required=True, help='Path to a .keras checkpoint')
    parser.add_argument('--games', '-g', type=int, default=100, help='Games per player')
    parser.add_argument('--seed', type=int, default=0, help='Random seed')
    parser.add_argument('--skip-random', action='store_true',
                        help='Skip the random baseline (it is the slow part on big runs)')
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)

    print(f"Evaluating {args.model} over {args.games} games per player\n")

    trainer = CNNTrainer()
    if not trainer.load_model(args.model):
        raise SystemExit(1)

    report('lookahead (trained agent)', trainer.evaluate(num_games=args.games))
    report('policy head (what the browser plays)',
           trainer.evaluate(num_games=args.games, use_policy_head=True))

    if not args.skip_random:
        report('random baseline', play_random_games(args.games))


if __name__ == '__main__':
    main()
