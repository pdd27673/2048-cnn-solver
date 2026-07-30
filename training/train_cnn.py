"""
CNN Training Script for 2048 AI - Optimized for Google Colab T4 GPU

This script trains a CNN model to play 2048 using self-play and reinforcement learning.
Optimized for Google Colab with T4 GPU acceleration.

Colab Setup:
    1. Runtime -> Change runtime type -> T4 GPU
    2. Install requirements: !pip install -r requirements.txt
    3. Run training with: !python train_cnn.py --colab

Local Setup:
    source venv/bin/activate  # On macOS/Linux
    pip install -r requirements.txt
    python train_cnn.py
"""

import numpy as np
from collections import deque
import json
import os
import sys
import argparse
from datetime import datetime
import time
import matplotlib.pyplot as plt

# TensorFlow imports with GPU optimization
try:
    import tensorflow as tf
    
    print(f"✅ TensorFlow {tf.__version__} loaded successfully")
    
    # Configure GPU memory growth (important for Colab)
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            print(f"✅ GPU acceleration enabled: {len(gpus)} GPU(s) detected")
            print(f"✅ GPU devices: {[gpu.name for gpu in gpus]}")
        except RuntimeError as e:
            print(f"⚠️  GPU setup error: {e}")
    else:
        print("ℹ️  No GPU detected - using CPU")

    # Enable mixed precision for T4 (improves performance).
    # Only on a GPU: float16 has no tensor cores to exploit on CPU, so it buys
    # nothing there while still costing the numerical headroom.
    MIXED_PRECISION = bool(gpus)
    if MIXED_PRECISION:
        policy = tf.keras.mixed_precision.Policy('mixed_float16')
        tf.keras.mixed_precision.set_global_policy(policy)
        print(f"✅ Mixed precision policy: {policy.name}")
    else:
        print("ℹ️  Mixed precision disabled (no GPU) - using float32")

    TF_AVAILABLE = True
    print("✅ TensorFlow initialization complete - neural network training enabled")
    
except ImportError as e:
    TF_AVAILABLE = False
    MIXED_PRECISION = False
    print(f"❌ TensorFlow import failed: {e}")
    print("❌ Running in limited mode - only random moves will be used")
except Exception as e:
    TF_AVAILABLE = False
    MIXED_PRECISION = False
    print(f"❌ TensorFlow setup failed: {e}")
    print("❌ Running in limited mode - only random moves will be used")

# TensorFlow.js import (optional, only for model conversion)
try:
    import tensorflowjs as tfjs
    TFJS_AVAILABLE = True
    print("✅ TensorFlow.js available for model conversion")
except ImportError:
    TFJS_AVAILABLE = False
    print("ℹ️  TensorFlow.js not available - model conversion will be skipped")

# Import our local modules

from model import build_export_model

# The trainer lives in trainer.py; this module owns the CLI, checkpointing and
# progress reporting around it. Re-exported so `from train_cnn import CNNTrainer`
# keeps working.
from trainer import CNNTrainer


# Measured over 300 games of uniformly random legal moves. Printed alongside
# training progress so "is it learning?" has an answer rather than a vibe.
RANDOM_BASELINE_SCORE = 1079
RANDOM_BASELINE_TILE = 105


def create_training_plots(stats, episode, final=False):
    """Create training progress plots for Colab visualization"""
    try:
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle(f'2048 CNN Training Progress - Episode {episode}', fontsize=16)

        # Plot 1: Scores over time
        axes[0, 0].plot(stats['episode_scores'])
        axes[0, 0].set_title('Episode Scores')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Score')
        axes[0, 0].grid(True)

        # Plot 2: Max tiles over time
        axes[0, 1].plot(stats['episode_max_tiles'])
        axes[0, 1].set_title('Max Tiles Achieved')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Max Tile')
        axes[0, 1].grid(True)

        # Plot 3: Epsilon decay
        axes[0, 2].plot(stats['epsilon_values'])
        axes[0, 2].set_title('Exploration Rate (Epsilon)')
        axes[0, 2].set_xlabel('Episode')
        axes[0, 2].set_ylabel('Epsilon')
        axes[0, 2].grid(True)

        # Plot 4: Greedy evaluation score, the metric that says whether the
        # agent is actually getting better (self-play score is muddied by
        # exploration).
        if stats['eval_episodes']:
            axes[1, 0].plot(stats['eval_episodes'], stats['eval_scores'], marker='o')
            axes[1, 0].axhline(RANDOM_BASELINE_SCORE, color='red', linestyle='--',
                               label=f'random ({RANDOM_BASELINE_SCORE})')
            axes[1, 0].legend()
        axes[1, 0].set_title('Greedy Evaluation Score')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Mean Score')
        axes[1, 0].grid(True)

        # Plot 5: Episode length
        axes[1, 1].plot(stats['episode_lengths'])
        axes[1, 1].set_title('Episode Length (Moves)')
        axes[1, 1].set_xlabel('Episode')
        axes[1, 1].set_ylabel('Moves per Episode')
        axes[1, 1].grid(True)

        # Plot 6: Training loss
        axes[1, 2].plot(stats['losses'])
        axes[1, 2].set_title('Training Loss')
        axes[1, 2].set_xlabel('Gradient Step')
        axes[1, 2].set_ylabel('Loss')
        axes[1, 2].grid(True)

        plt.tight_layout()

        if final:
            plt.savefig('training_plots_final.png', dpi=300, bbox_inches='tight')
        else:
            plt.savefig(f'training_plots_episode_{episode}.png', dpi=150, bbox_inches='tight')

        plt.close(fig)

    except Exception as e:
        print(f"Error creating plots: {e}")


def export_tfjs(model, output_dir):
    """Write a TensorFlow.js copy of the model next to the checkpoint."""
    if not TFJS_AVAILABLE:
        print("  (TensorFlow.js not available - skipping web export)")
        return

    try:
        tfjs.converters.save_keras_model(
            # Export through the Keras 2 copy - tfjs-layers cannot read Keras 3
            # topology. See model.build_export_model.
            build_export_model(model),
            output_dir,
            # float16 for every weight, halving the download
            quantization_dtype_map={'float16': '*'}
        )
        print(f"  TensorFlow.js model written to {output_dir}/")
    except Exception as e:
        print(f"  TensorFlow.js conversion failed: {e}")


def save_checkpoint(trainer, path, save_tfjs):
    """Save a model checkpoint, plus its TensorFlow.js copy if requested."""
    trainer.save_model(f"{path}.keras")

    metadata = {
        'steps_done': trainer.steps_done,
        'epsilon': trainer.epsilon,
        'batch_size': trainer.batch_size,
        'memory_size': len(trainer.memory),
        'recent_loss': float(np.mean(trainer.losses[-100:])) if trainer.losses else 0.0,
    }
    with open(f"{path}_metadata.json", 'w') as f:
        json.dump(metadata, f, indent=2)

    print(f"  Model saved to {path}.keras")

    if save_tfjs:
        export_tfjs(trainer.model, f"{path}_tfjs")


def main(args):
    """Main training loop"""
    trainer = CNNTrainer(
        learning_rate=args.learning_rate,
        batch_size=args.batch_size,
        memory_size=args.memory_size,
        gamma=args.gamma,
        epsilon_decay_steps=args.epsilon_decay,
        target_update=args.target_update,
        train_every=args.train_every,
        learning_starts=args.learning_starts,
    )

    training_start_time = time.time()

    print("Starting 2048 CNN Training")
    print(f"Training started at: {datetime.now()}")
    print("Configuration:")
    print(f"  Episodes: {args.episodes}")
    print(f"  Batch size: {args.batch_size}")
    print(f"  Learning rate: {args.learning_rate}")
    print(f"  Memory size: {args.memory_size}")
    print(f"  Epsilon decay steps: {args.epsilon_decay}")
    print(f"  Train every: {args.train_every} steps")
    print(f"  Save interval: {args.save_interval} episodes")
    print(f"  Eval interval: {args.eval_interval} episodes ({args.eval_games} games)")
    if TF_AVAILABLE:
        print(f"  GPU available: {tf.config.list_physical_devices('GPU')}")
    print(f"  Random-play baseline for reference: score {RANDOM_BASELINE_SCORE}, "
          f"max tile {RANDOM_BASELINE_TILE}")

    num_episodes = args.episodes
    save_interval = args.save_interval

    os.makedirs('models', exist_ok=True)

    stats = {
        'episode_scores': [],
        'episode_max_tiles': [],
        'episode_lengths': [],
        'epsilon_values': [],
        'training_time': [],
        'memory_usage': [],
        'losses': [],
        'eval_episodes': [],
        'eval_scores': [],
        'eval_max_tiles': [],
    }

    episode_times = deque(maxlen=100)
    best_score = 0
    best_max_tile = 0

    # Resume from checkpoint if specified
    if args.resume:
        if trainer.load_model(args.resume):
            print(f"Resumed training from {args.resume}")
        else:
            print(f"Failed to resume from {args.resume}, starting fresh")

    def write_stats(episode):
        stats['losses'] = [float(x) for x in trainer.losses]
        payload = dict(stats)
        payload.update({
            'best_score': float(best_score),
            'best_max_tile': int(best_max_tile),
            'total_training_time': time.time() - training_start_time,
            'random_baseline_score': RANDOM_BASELINE_SCORE,
            'random_baseline_max_tile': RANDOM_BASELINE_TILE,
        })
        with open(f'training_stats_episode_{episode}.json', 'w') as f:
            json.dump(payload, f, indent=2)

    for episode in range(num_episodes):
        episode_start = time.time()

        score, max_tile, length = trainer.self_play_episode()

        episode_time = time.time() - episode_start
        episode_times.append(episode_time)

        stats['episode_scores'].append(float(score))
        stats['episode_max_tiles'].append(int(max_tile))
        stats['episode_lengths'].append(int(length))
        stats['epsilon_values'].append(float(trainer.epsilon))
        stats['training_time'].append(float(episode_time))
        stats['memory_usage'].append(len(trainer.memory))

        best_score = max(best_score, score)
        best_max_tile = max(best_max_tile, max_tile)

        if episode % 10 == 0:
            avg_score = np.mean(stats['episode_scores'][-10:])
            avg_max_tile = np.mean(stats['episode_max_tiles'][-10:])
            avg_episode_time = np.mean(list(episode_times))
            recent_loss = np.mean(trainer.losses[-50:]) if trainer.losses else 0

            print(f"Episode {episode}: Score: {avg_score:.1f}, MaxTile: {avg_max_tile:.0f}, "
                  f"Epsilon: {trainer.epsilon:.4f}, Loss: {recent_loss:.4f}, "
                  f"Steps: {trainer.steps_done}, Time: {avg_episode_time:.2f}s", flush=True)

            if args.colab and episode % 50 == 0:
                memory_pct = len(trainer.memory) / trainer.memory_size * 100
                print(f"  Memory usage: {len(trainer.memory)}/{trainer.memory_size} ({memory_pct:.1f}%)")
                print(f"  Best so far - Score: {best_score}, Max Tile: {best_max_tile}")

        # Greedy evaluation: self-play scores include exploration noise, so this
        # is the number that says whether the agent is improving.
        if args.eval_interval > 0 and episode > 0 and episode % args.eval_interval == 0:
            result = trainer.evaluate(num_games=args.eval_games)
            stats['eval_episodes'].append(episode)
            stats['eval_scores'].append(result['mean_score'])
            stats['eval_max_tiles'].append(result['mean_max_tile'])
            print(f"  [eval @ {episode}] mean score {result['mean_score']:.0f} "
                  f"(random {RANDOM_BASELINE_SCORE}), mean max tile "
                  f"{result['mean_max_tile']:.0f}, best tile {result['best_max_tile']}",
                  flush=True)

        if episode % save_interval == 0 and episode > 0:
            write_stats(episode)
            if TF_AVAILABLE:
                save_checkpoint(
                    trainer, f"models/2048_cnn_model_episode_{episode}", args.save_tfjs
                )
                if args.colab and episode >= 100:
                    create_training_plots(stats, episode)
            print(f"Checkpoint saved at episode {episode}")

    print("Training completed!")
    print(f"Final average score: {np.mean(stats['episode_scores'][-100:]):.1f}")
    print(f"Final average max tile: {np.mean(stats['episode_max_tiles'][-100:]):.1f}")
    print(f"Best score achieved: {best_score}")
    print(f"Best max tile achieved: {best_max_tile}")
    print(f"Total training time: {(time.time() - training_start_time) / 3600:.2f} hours")

    # Final greedy evaluation, including the policy head on its own - that is
    # what the browser runs, so it is worth knowing how much it lost to
    # distillation.
    if args.eval_games > 0:
        lookahead = trainer.evaluate(num_games=args.eval_games)
        policy_only = trainer.evaluate(num_games=args.eval_games, use_policy_head=True)
        print("Final evaluation:")
        print(f"  lookahead   : mean score {lookahead['mean_score']:.0f}, "
              f"mean max tile {lookahead['mean_max_tile']:.0f}, "
              f"best tile {lookahead['best_max_tile']}")
        print(f"  policy head : mean score {policy_only['mean_score']:.0f}, "
              f"mean max tile {policy_only['mean_max_tile']:.0f}, "
              f"best tile {policy_only['best_max_tile']}  <- what the browser plays")
        print(f"  random      : mean score {RANDOM_BASELINE_SCORE}, "
              f"mean max tile {RANDOM_BASELINE_TILE}")
        stats['final_eval_lookahead'] = lookahead
        stats['final_eval_policy_head'] = policy_only

    write_stats(num_episodes)

    if TF_AVAILABLE:
        save_checkpoint(trainer, "models/2048_cnn_model_final", args.save_tfjs)
        print("Final model saved to models/2048_cnn_model_final.keras")

    if args.colab:
        create_training_plots(stats, num_episodes, final=True)
        print("Training plots saved to 'training_plots_final.png'")

    return trainer, stats


def parse_arguments():
    """Parse command line arguments for training configuration"""
    parser = argparse.ArgumentParser(description='Train the 2048 CNN by self-play')

    # Training parameters
    parser.add_argument('--episodes', type=int, default=5000,
                       help='Number of training episodes (default: 5000)')
    parser.add_argument('--batch-size', type=int, default=128,
                       help='Batch size for training (default: 128)')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate (default: 0.001)')
    parser.add_argument('--memory-size', type=int, default=50000,
                       help='Replay memory size (default: 50000)')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor (default: 0.99)')
    parser.add_argument('--epsilon-decay', type=int, default=100000,
                       help='Environment steps to decay epsilon over (default: 100000)')
    parser.add_argument('--target-update', type=int, default=1000,
                       help='Steps between target network syncs (default: 1000)')
    parser.add_argument('--train-every', type=int, default=8,
                       help='Environment steps between gradient updates (default: 8)')
    parser.add_argument('--learning-starts', type=int, default=2000,
                       help='Transitions to collect before the first update (default: 2000)')
    parser.add_argument('--save-interval', type=int, default=250,
                       help='Episodes between model saves (default: 250)')

    # Evaluation
    parser.add_argument('--eval-interval', type=int, default=100,
                       help='Episodes between greedy evaluations, 0 to disable (default: 100)')
    parser.add_argument('--eval-games', type=int, default=20,
                       help='Games per evaluation (default: 20)')

    # Platform options
    parser.add_argument('--colab', action='store_true',
                       help='Enable Colab-specific optimizations')
    parser.add_argument('--save-tfjs', action='store_true', default=True,
                       help='Save TensorFlow.js model (default: True)')
    parser.add_argument('--no-tfjs', action='store_true',
                       help='Skip TensorFlow.js conversion')

    # Resume training
    parser.add_argument('--resume', type=str,
                       help='Path to model checkpoint to resume from')

    args = parser.parse_args()

    # Handle no-tfjs flag
    if args.no_tfjs:
        args.save_tfjs = False

    return args


if __name__ == "__main__":
    args = parse_arguments()

    # Auto-detect Colab environment
    if 'COLAB_GPU' in os.environ or 'google.colab' in sys.modules:
        args.colab = True
        print("Google Colab environment detected - enabling Colab optimizations")

    main(args)
