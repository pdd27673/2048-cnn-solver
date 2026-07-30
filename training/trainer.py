"""
CNN Trainer for 2048 AI using self-play and reinforcement learning.

This module implements the CNNTrainer class that handles:
- Self-play episode generation with epsilon-greedy exploration
- Experience replay memory management
- Batch training with combined value and policy losses
- Model checkpointing and progress monitoring

Algorithm: afterstate TD(0) learning
------------------------------------
A move in 2048 has two halves: the player slides and merges the tiles (fully
deterministic), and then the game spawns a random tile. The board in between is
the *afterstate*, and it is the only part of the transition the agent controls.
Attaching the value function to afterstates rather than states therefore removes
the spawn randomness from the value estimate, which is why it is the standard
formulation for 2048.

  - Action selection: play argmax_a [ reward(s, a) + gamma * V(afterstate(s, a)) ]
  - Value target:     V(s'_t) <- max_a [ reward(s_t+1, a) + gamma * V(afterstate(s_t+1, a)) ]
                      (zero when s_t+1 is terminal)
  - Policy head:      trained to reproduce the move that lookahead chose

The policy head exists because the browser runs a single forward pass and reads
the policy - it cannot afford the four-way lookahead. Distilling the lookahead
choice into the policy is what makes the deployed model play like the trained
agent.

Note on what this replaced: the previous implementation selected moves with
argmax over the policy head, and trained that head with plain cross-entropy
against the action it had just taken. Reward only ever entered the value head,
and the value head was never consulted for a move. No reward signal could reach
action selection, so training could not improve play no matter how long it ran.
"""

import numpy as np
import tensorflow as tf
from tensorflow import keras
import random
import json
import os
from collections import deque, namedtuple
from typing import List, Tuple, Dict, Optional

from game_engine import Game2048Engine, encode_boards_for_cnn
from model import create_model, compile_model


# One self-play transition. Boards are kept as raw 4x4 integer grids and encoded
# in batches at training time: a one-hot 4x4x16 float32 tensor is 16x larger than
# the board it came from, and the replay buffer holds tens of thousands of them.
Transition = namedtuple(
    'Transition', ['state', 'afterstate', 'next_state', 'greedy_action', 'done']
)


class CNNTrainer:
    """
    CNN Trainer class for 2048 AI using reinforcement learning with self-play.
    """

    def __init__(
        self,
        model: Optional[keras.Model] = None,
        learning_rate: float = 0.001,
        batch_size: int = 128,
        memory_size: int = 50000,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_final: float = 0.05,
        epsilon_decay_steps: int = 100000,
        target_update: int = 1000,
        train_every: int = 8,
        learning_starts: int = 2000,
        reward_scale: float = 1000.0,
        policy_loss_weight: float = 1.0,
    ):
        """
        Initialize the CNN trainer.

        Args:
            model: Pre-initialized model (if None, creates new one)
            learning_rate: Learning rate for the optimizer
            batch_size: Batch size for training
            memory_size: Size of experience replay buffer
            gamma: Discount factor for future rewards
            epsilon_start: Exploration rate at step 0
            epsilon_final: Exploration rate after the decay schedule
            epsilon_decay_steps: Environment steps over which epsilon decays
            target_update: Environment steps between target network syncs
            train_every: Environment steps between gradient updates
            learning_starts: Transitions to collect before the first update
            reward_scale: Divisor applied to merge rewards, keeping values O(1)
            policy_loss_weight: Weight of the policy distillation loss
        """
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.memory_size = memory_size
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_final = epsilon_final
        self.epsilon_decay_steps = epsilon_decay_steps
        self.target_update = target_update
        self.train_every = train_every
        self.learning_starts = learning_starts
        self.reward_scale = reward_scale
        self.policy_loss_weight = policy_loss_weight

        # Experience replay memory
        self.memory = deque(maxlen=memory_size)

        # Training state
        self.steps_done = 0
        self.epsilon = epsilon_start
        self.losses = []

        # Initialize or use provided model
        if model is None:
            self.model = compile_model(create_model(), learning_rate=learning_rate)
        else:
            self.model = model
            if self.model.optimizer is None:
                self.model = compile_model(self.model, learning_rate=learning_rate)

        # Mixed precision needs loss scaling or float16 gradients underflow.
        # Detect it from the active policy so this holds however it was enabled.
        self.mixed_precision = (
            keras.mixed_precision.global_policy().name == 'mixed_float16'
        )
        if self.mixed_precision and not isinstance(
            self.model.optimizer, keras.mixed_precision.LossScaleOptimizer
        ):
            self.model.optimizer = keras.mixed_precision.LossScaleOptimizer(
                self.model.optimizer
            )

        # Target network: bootstrapping off a slowly-updated copy keeps the TD
        # targets from chasing the weights that are being updated.
        self.target_model = create_model()
        self.target_model.set_weights(self.model.get_weights())

        # Scratch engine used for afterstate enumeration, so target computation
        # does not allocate an engine per sample.
        self._scratch = Game2048Engine()

        # Training statistics
        self.training_stats = {
            'episodes': 0,
            'total_games': 0,
            'avg_score': 0.0,
            'avg_max_tile': 0.0,
            'loss_history': [],
            'epsilon_history': []
        }

    # ------------------------------------------------------------------
    # Exploration schedule
    # ------------------------------------------------------------------

    def get_epsilon_for_step(self, step: int) -> float:
        """Linearly annealed exploration rate for a given environment step."""
        if step >= self.epsilon_decay_steps:
            return self.epsilon_final
        fraction = step / self.epsilon_decay_steps
        return self.epsilon_start + fraction * (self.epsilon_final - self.epsilon_start)

    # ------------------------------------------------------------------
    # Replay memory
    # ------------------------------------------------------------------

    def store_experience(self, state, afterstate, next_state, greedy_action, done) -> None:
        """
        Store one transition in memory.

        Args:
            state: Board before the move (4x4)
            afterstate: Board after sliding/merging, before the tile spawn (4x4)
            next_state: Board after the tile spawn (4x4)
            greedy_action: Move the lookahead preferred at `state` (0-3)
            done: Whether the game ended after this move
        """
        self.memory.append(Transition(
            state=np.asarray(state, dtype=np.int32),
            afterstate=np.asarray(afterstate, dtype=np.int32),
            next_state=np.asarray(next_state, dtype=np.int32),
            greedy_action=int(greedy_action),
            done=bool(done),
        ))

    def sample_batch(self, batch_size: Optional[int] = None) -> Optional[List[Transition]]:
        """
        Sample a batch of transitions from memory.

        Returns:
            List of Transitions, or None if there are not enough yet
        """
        if batch_size is None:
            batch_size = self.batch_size

        if len(self.memory) < batch_size:
            return None

        return random.sample(self.memory, batch_size)

    # ------------------------------------------------------------------
    # Value estimation
    # ------------------------------------------------------------------

    def _values(self, boards, model=None) -> np.ndarray:
        """Value estimates for a list of raw boards, as a flat array."""
        if len(boards) == 0:
            return np.zeros(0, dtype=np.float32)

        encoded = encode_boards_for_cnn(boards)
        values, _ = (model or self.model)(encoded, training=False)
        return values.numpy().astype(np.float32).flatten()

    def _enumerate_afterstates(self, board) -> Tuple[List[np.ndarray], List[float], List[int]]:
        """
        Every legal move from a board, as (afterstates, scaled rewards, moves).
        """
        self._scratch.set_state(board)
        afterstates, rewards, moves = [], [], []

        for move in range(4):
            afterstate, gained, changed = self._scratch.get_afterstate(move)
            if changed:
                afterstates.append(afterstate)
                rewards.append(gained / self.reward_scale)
                moves.append(move)

        return afterstates, rewards, moves

    def get_action(self, board, valid_moves: Optional[List[int]] = None) -> int:
        """
        The move the agent would play: one-ply lookahead over afterstate values.

        Args:
            board: Current 4x4 board
            valid_moves: Optional restriction of the moves to consider

        Returns:
            Selected move (0-3)
        """
        afterstates, rewards, moves = self._enumerate_afterstates(board)

        if valid_moves is not None:
            keep = [i for i, move in enumerate(moves) if move in valid_moves]
            afterstates = [afterstates[i] for i in keep]
            rewards = [rewards[i] for i in keep]
            moves = [moves[i] for i in keep]

        if not moves:
            raise ValueError('No valid moves available for this board')

        q_values = np.array(rewards) + self.gamma * self._values(afterstates)
        return moves[int(np.argmax(q_values))]

    # ------------------------------------------------------------------
    # Self-play
    # ------------------------------------------------------------------

    def self_play_episode(self, max_moves: int = 2000) -> Tuple[int, int, int]:
        """
        Play one game with epsilon-greedy exploration over the lookahead policy,
        storing every transition and training periodically.

        Returns:
            Tuple of (final_score, max_tile, num_moves)
        """
        game = Game2048Engine()
        num_moves = 0

        while num_moves < max_moves:
            afterstates, rewards, moves = self._enumerate_afterstates(game.get_board())
            if not moves:
                break

            self.epsilon = self.get_epsilon_for_step(self.steps_done)

            q_values = np.array(rewards) + self.gamma * self._values(afterstates)
            greedy_index = int(np.argmax(q_values))
            greedy_action = moves[greedy_index]

            if random.random() < self.epsilon:
                index = random.randrange(len(moves))
            else:
                index = greedy_index

            state_board = game.get_board()
            game.move(moves[index])

            done = game.is_game_over()
            self.store_experience(
                state=state_board,
                afterstate=afterstates[index],
                next_state=game.get_board(),
                # The policy head learns the move lookahead preferred, not the
                # exploratory move that may have been played instead.
                greedy_action=greedy_action,
                done=done,
            )

            num_moves += 1
            self.steps_done += 1

            if (self.steps_done % self.target_update) == 0:
                self.target_model.set_weights(self.model.get_weights())

            if (
                len(self.memory) >= max(self.batch_size, self.learning_starts)
                and (self.steps_done % self.train_every) == 0
            ):
                loss = self.train_batch()
                if loss is not None:
                    self.losses.append(loss)

            if done:
                break

        return game.get_score(), game.get_max_tile(), num_moves

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def _compute_value_targets(self, batch: List[Transition]) -> np.ndarray:
        """
        TD targets for the afterstates in a batch.

        For each transition the target is the best available
        `reward + gamma * V(next afterstate)` from the state the environment
        landed in, evaluated with the target network. Terminal transitions get a
        target of zero: there is nothing left to collect.
        """
        boards, rewards, owners = [], [], []

        for index, transition in enumerate(batch):
            if transition.done:
                continue
            next_afterstates, next_rewards, _ = self._enumerate_afterstates(
                transition.next_state
            )
            for afterstate, reward in zip(next_afterstates, next_rewards):
                boards.append(afterstate)
                rewards.append(reward)
                owners.append(index)

        targets = np.full(len(batch), -np.inf, dtype=np.float32)

        if boards:
            values = self._values(boards, model=self.target_model)
            q_values = np.array(rewards, dtype=np.float32) + self.gamma * values
            np.maximum.at(targets, np.array(owners), q_values)

        # Terminal transitions (and any state with no legal move) stay at zero.
        targets[np.isneginf(targets)] = 0.0
        return targets.reshape(-1, 1)

    def train_batch(self) -> Optional[float]:
        """
        Train the model on a batch of experiences from memory.

        Returns:
            Combined loss value, or None if not enough experiences
        """
        batch = self.sample_batch()
        if batch is None:
            return None

        target_values = self._compute_value_targets(batch)
        greedy_actions = np.array([t.greedy_action for t in batch], dtype=np.int64)

        states = encode_boards_for_cnn([t.state for t in batch])
        afterstates = encode_boards_for_cnn([t.afterstate for t in batch])

        # The value head is trained on afterstates and the policy head on
        # states, so both go through the network as one batch and the outputs
        # are sliced apart - one forward pass instead of two.
        combined = np.concatenate([states, afterstates], axis=0)
        split = len(batch)

        with tf.GradientTape() as tape:
            values, policies = self.model(combined, training=True)

            predicted_values = values[split:]
            predicted_policies = policies[:split]

            value_loss = tf.reduce_mean(
                tf.keras.losses.mse(target_values, predicted_values)
            )
            policy_loss = tf.reduce_mean(
                tf.keras.losses.sparse_categorical_crossentropy(
                    greedy_actions, predicted_policies
                )
            )

            total_loss = value_loss + self.policy_loss_weight * policy_loss

            scaled_loss = (
                self.model.optimizer.scale_loss(total_loss)
                if self.mixed_precision else total_loss
            )

        gradients = tape.gradient(scaled_loss, self.model.trainable_variables)
        self.model.optimizer.apply_gradients(
            zip(gradients, self.model.trainable_variables)
        )

        return float(total_loss.numpy())

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def evaluate(self, num_games: int = 20, use_policy_head: bool = False) -> Dict:
        """
        Play games greedily and report how the agent is doing.

        Args:
            num_games: Number of games to play
            use_policy_head: Score the policy head on its own (what the browser
                runs) instead of the full lookahead

        Returns:
            Dict with mean/median score and mean max tile
        """
        scores, max_tiles = [], []

        for _ in range(num_games):
            game = Game2048Engine()
            while True:
                valid_moves = game.get_valid_moves()
                if not valid_moves:
                    break

                if use_policy_head:
                    encoded = encode_boards_for_cnn([game.get_board()])
                    _, policy = self.model(encoded, training=False)
                    probabilities = policy.numpy()[0]
                    masked = np.full(4, -np.inf)
                    for move in valid_moves:
                        masked[move] = probabilities[move]
                    move = int(np.argmax(masked))
                else:
                    move = self.get_action(game.get_board(), valid_moves)

                game.move(move)

            scores.append(game.get_score())
            max_tiles.append(game.get_max_tile())

        return {
            'mean_score': float(np.mean(scores)),
            'median_score': float(np.median(scores)),
            'mean_max_tile': float(np.mean(max_tiles)),
            'best_score': int(np.max(scores)),
            'best_max_tile': int(np.max(max_tiles)),
        }

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    @staticmethod
    def _stats_path_for(filepath: str) -> str:
        """
        Derive the training-stats path from a model path.

        Stripping the extension rather than replacing a hard-coded '.h5' keeps
        the stats file from landing on top of the model itself when the model is
        saved in any other format (str.replace is a no-op on a '.keras' path,
        which used to overwrite the freshly saved weights with JSON).
        """
        return os.path.splitext(filepath)[0] + '_stats.json'

    def save_model(self, filepath: str) -> None:
        """Save the trained model."""
        directory = os.path.dirname(filepath)
        if directory:
            os.makedirs(directory, exist_ok=True)

        self.model.save(filepath)

        with open(self._stats_path_for(filepath), 'w') as f:
            json.dump(self.training_stats, f, indent=2)

    def load_model(self, filepath: str) -> bool:
        """Load a trained model and resync the target network."""
        try:
            self.model = tf.keras.models.load_model(filepath)
            if self.model.optimizer is None:
                self.model = compile_model(self.model, learning_rate=self.learning_rate)
            self.target_model.set_weights(self.model.get_weights())
        except Exception as error:
            print(f"Error loading model: {error}")
            return False

        stats_path = self._stats_path_for(filepath)
        if os.path.exists(stats_path):
            with open(stats_path, 'r') as f:
                self.training_stats = json.load(f)

        print(f"Model loaded from {filepath}")
        return True
