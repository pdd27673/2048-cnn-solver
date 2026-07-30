"""
Test script for the CNNTrainer class to verify functionality.
"""

import numpy as np

from trainer import CNNTrainer, Transition
from game_engine import Game2048Engine


def test_trainer_initialization():
    """Test CNNTrainer initialization"""
    print("=== Testing Trainer Initialization ===")

    trainer = CNNTrainer(
        learning_rate=0.001,
        memory_size=1000,
        batch_size=8,
        epsilon_start=0.2,
    )

    print(f"Model type: {type(trainer.model)}")
    print(f"Memory size: {len(trainer.memory)}")
    print(f"Batch size: {trainer.batch_size}")
    print(f"Epsilon: {trainer.epsilon}")

    assert trainer.model is not None, "Model should be initialized"
    assert trainer.target_model is not None, "Target model should be initialized"
    assert len(trainer.memory) == 0, "Memory should start empty"
    assert trainer.epsilon == 0.2, "Epsilon should be set correctly"

    # Target network must start as an exact copy or the first TD targets are noise
    for online, target in zip(trainer.model.get_weights(), trainer.target_model.get_weights()):
        assert np.array_equal(online, target), "Target network should mirror the model"

    print("✅ Trainer initialization test passed!\n")


def test_afterstates():
    """Test that afterstates exclude the random tile spawn"""
    print("=== Testing Afterstates ===")

    game = Game2048Engine()
    game.set_state(np.array([
        [2, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.int32))

    afterstate, gained, changed = game.get_afterstate(3)  # left
    print(f"Afterstate after moving left:\n{afterstate}")
    print(f"Reward: {gained}, changed: {changed}")

    assert changed, "Move should change the board"
    assert gained == 4, f"Merging 2+2 should score 4, got {gained}"
    assert afterstate[0, 0] == 4, "Merged tile should be at the left"
    assert afterstate.sum() == 4, "Afterstate must not contain a spawned tile"

    # The query must not mutate the engine
    assert game.get_board()[0, 1] == 2, "get_afterstate should leave the board alone"
    assert game.get_score() == 0, "get_afterstate should leave the score alone"

    # A move into a wall changes nothing
    _, _, changed_right = game.get_afterstate(1)
    game.set_state(np.array([
        [2, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.int32))
    _, _, changed_left = game.get_afterstate(3)
    assert not changed_left, "Moving left into the wall should not change the board"

    print("✅ Afterstate test passed!\n")


def test_experience_storage():
    """Test experience storage and sampling"""
    print("=== Testing Experience Storage ===")

    trainer = CNNTrainer(memory_size=100, batch_size=4)

    for i in range(10):
        board = np.random.choice([0, 2, 4, 8], size=(4, 4)).astype(np.int32)
        trainer.store_experience(board, board, board, i % 4, i == 9)

    print(f"Memory size after storing 10 experiences: {len(trainer.memory)}")
    assert len(trainer.memory) == 10, "Should have 10 experiences"

    batch = trainer.sample_batch()
    print(f"Sampled batch size: {len(batch) if batch else 0}")
    assert batch is not None, "Should be able to sample batch"
    assert len(batch) == 4, "Batch size should be 4"
    assert isinstance(batch[0], Transition), "Batch entries should be Transitions"

    # Buffer must be bounded
    for i in range(200):
        board = np.zeros((4, 4), dtype=np.int32)
        trainer.store_experience(board, board, board, 0, False)
    assert len(trainer.memory) == 100, "Memory should be capped at memory_size"

    print("✅ Experience storage test passed!\n")


def test_action_selection():
    """Test that action selection returns legal moves via afterstate lookahead"""
    print("=== Testing Action Selection ===")

    trainer = CNNTrainer()

    game = Game2048Engine()
    valid_moves = game.get_valid_moves()
    print(f"Valid moves: {valid_moves}")

    action = trainer.get_action(game.get_board(), valid_moves)
    print(f"Selected action: {action}")
    assert action in valid_moves, f"Action {action} should be in valid moves {valid_moves}"

    # Selection is deterministic for a fixed board and fixed weights
    repeats = [trainer.get_action(game.get_board(), valid_moves) for _ in range(5)]
    assert len(set(repeats)) == 1, f"Greedy selection should be deterministic, got {repeats}"

    # Restricting the candidate set must be respected
    restricted = [m for m in valid_moves][:1]
    assert trainer.get_action(game.get_board(), restricted) == restricted[0], \
        "Selection should stay inside the supplied valid moves"

    # A board with an obvious merge: the lookahead reward term should dominate
    # for a freshly initialised network, whose values are all near zero.
    game.set_state(np.array([
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [64, 64, 2, 0],
    ], dtype=np.int32))
    merge_action = trainer.get_action(game.get_board(), game.get_valid_moves())
    print(f"Action on a board with a 64+64 merge available: {merge_action}")

    print("✅ Action selection test passed!\n")


def test_epsilon_schedule():
    """Test the linear exploration schedule"""
    print("=== Testing Epsilon Schedule ===")

    trainer = CNNTrainer(epsilon_start=1.0, epsilon_final=0.05, epsilon_decay_steps=1000)

    start = trainer.get_epsilon_for_step(0)
    middle = trainer.get_epsilon_for_step(500)
    end = trainer.get_epsilon_for_step(1000)
    beyond = trainer.get_epsilon_for_step(10000)

    print(f"epsilon at step 0/500/1000/10000: {start:.3f} {middle:.3f} {end:.3f} {beyond:.3f}")

    assert start == 1.0, "Should start at epsilon_start"
    assert abs(middle - 0.525) < 1e-6, f"Should be halfway at the midpoint, got {middle}"
    assert end == 0.05, "Should reach epsilon_final at the end of the schedule"
    assert beyond == 0.05, "Should stay at epsilon_final afterwards"

    print("✅ Epsilon schedule test passed!\n")


def test_value_targets():
    """Test TD target construction"""
    print("=== Testing Value Targets ===")

    trainer = CNNTrainer(batch_size=2)

    board = np.array([
        [2, 4, 8, 16],
        [4, 8, 16, 32],
        [8, 16, 32, 64],
        [16, 32, 64, 128],
    ], dtype=np.int32)

    # A terminal transition must bootstrap to nothing
    terminal = Transition(board, board, board, 0, True)
    # A live transition should bootstrap to something finite
    live_board = np.array([
        [2, 2, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
        [0, 0, 0, 0],
    ], dtype=np.int32)
    live = Transition(live_board, live_board, live_board, 0, False)

    targets = trainer._compute_value_targets([terminal, live])
    print(f"targets: {targets.flatten()}")

    assert targets.shape == (2, 1), f"Targets should be column-shaped, got {targets.shape}"
    assert targets[0, 0] == 0.0, "Terminal transition should have a zero target"
    assert np.isfinite(targets[1, 0]), "Live transition should have a finite target"

    # A board with no legal move also bootstraps to zero even if not flagged done
    dead = np.array([
        [2, 4, 2, 4],
        [4, 2, 4, 2],
        [2, 4, 2, 4],
        [4, 2, 4, 2],
    ], dtype=np.int32)
    dead_targets = trainer._compute_value_targets([Transition(dead, dead, dead, 0, False)])
    assert dead_targets[0, 0] == 0.0, "A state with no legal move should target zero"

    print("✅ Value target test passed!\n")


def test_self_play_episode():
    """Test self-play episode generation"""
    print("=== Testing Self-Play Episode ===")

    trainer = CNNTrainer(epsilon_start=0.5, epsilon_final=0.5, learning_starts=10**9)

    print("Playing one episode...")
    score, max_tile, num_moves = trainer.self_play_episode(max_moves=60)

    print("Episode results:")
    print(f"  Final score: {score}")
    print(f"  Max tile: {max_tile}")
    print(f"  Number of moves: {num_moves}")
    print(f"  Experiences stored: {len(trainer.memory)}")

    assert score >= 0, "Score should be non-negative"
    assert max_tile >= 2, "Max tile should be at least 2"
    assert num_moves > 0, "Should have played some moves"
    assert len(trainer.memory) == num_moves, "Should store one experience per move"

    for transition in trainer.memory:
        assert transition.state.shape == (4, 4), "States are stored as raw boards"
        assert 0 <= transition.greedy_action <= 3, "Greedy action should be a valid move index"
        # The afterstate never contains the spawned tile, so it holds at most as
        # many tiles as the state it followed.
        assert np.count_nonzero(transition.afterstate) <= np.count_nonzero(transition.next_state), \
            "Afterstate should precede the tile spawn"

    print("✅ Self-play episode test passed!\n")


def test_batch_training():
    """Test batch training functionality"""
    print("=== Testing Batch Training ===")

    trainer = CNNTrainer(batch_size=8, memory_size=500, learning_starts=10**9)

    print("Generating experiences...")
    for _ in range(2):
        trainer.self_play_episode(max_moves=60)

    print(f"Total experiences: {len(trainer.memory)}")
    assert len(trainer.memory) >= trainer.batch_size, "Need experiences to train on"

    weights_before = trainer.model.get_weights()[0].copy()

    loss = trainer.train_batch()
    print(f"Training loss: {loss:.4f}")

    assert loss is not None, "Should return a loss value"
    assert np.isfinite(loss), "Loss should be finite"
    assert loss >= 0, "Loss should be non-negative"

    weights_after = trainer.model.get_weights()[0]
    assert not np.array_equal(weights_before, weights_after), \
        "A training step should actually update the weights"

    # The target network must not drift with the online network
    trainer.train_batch()
    assert not np.array_equal(
        trainer.model.get_weights()[0], trainer.target_model.get_weights()[0]
    ), "Target network should lag behind the online network between syncs"

    print("✅ Batch training test passed!\n")


def test_learning_reduces_value_error():
    """Repeated updates on a fixed batch should fit it"""
    print("=== Testing That Training Reduces Loss ===")

    trainer = CNNTrainer(batch_size=16, memory_size=200, learning_rate=1e-3,
                         learning_starts=10**9)
    trainer.self_play_episode(max_moves=80)

    first = trainer.train_batch()
    for _ in range(30):
        trainer.train_batch()
    last = trainer.train_batch()

    print(f"loss before: {first:.4f}  after 30 updates: {last:.4f}")
    assert last < first, f"Loss should fall with training ({first:.4f} -> {last:.4f})"

    print("✅ Loss reduction test passed!\n")


def test_evaluate():
    """Test the greedy evaluation helper"""
    print("=== Testing Evaluation ===")

    trainer = CNNTrainer()

    result = trainer.evaluate(num_games=2)
    print(f"lookahead: {result}")
    assert result['mean_score'] > 0, "Games should score something"
    assert result['mean_max_tile'] >= 2, "Games should reach at least a 2 tile"

    policy_result = trainer.evaluate(num_games=2, use_policy_head=True)
    print(f"policy head: {policy_result}")
    assert policy_result['mean_score'] > 0, "Policy-head games should score something"

    print("✅ Evaluation test passed!\n")


if __name__ == "__main__":
    print("Testing CNNTrainer Implementation")
    print("=" * 60)

    test_trainer_initialization()
    test_afterstates()
    test_experience_storage()
    test_action_selection()
    test_epsilon_schedule()
    test_value_targets()
    test_self_play_episode()
    test_batch_training()
    test_learning_reduces_value_error()
    test_evaluate()

    print("🎉 All trainer tests passed!")
    print("The CNNTrainer is ready for training.")
