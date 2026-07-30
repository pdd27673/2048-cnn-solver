# 2048 CNN Training

This directory contains the Python scripts for training the CNN model to play 2048.

## 🚨 VIRTUAL ENVIRONMENT REQUIRED

**ALWAYS use a Python virtual environment when working with this project!**

## Quick Setup

### 1. Create and Activate Virtual Environment
```bash
# Navigate to training directory
cd training/

# Create virtual environment (only needed once)
python3 -m venv venv

# Activate virtual environment (required every time)
source venv/bin/activate  # On macOS/Linux
# venv\Scripts\activate    # On Windows
```

### 2. Install Dependencies
```bash
# Make sure venv is activated first!
pip install --upgrade pip
pip install -r requirements.txt
```

Needs **Python 3.9-3.12** — TensorFlow 2.18 publishes no wheels for 3.13+.
The versions in `requirements.txt` are pinned deliberately; see the comment at
the top of that file before bumping any of them.

### 3. Verify Installation
```bash
# Check TensorFlow
python -c "import tensorflow as tf; print('TensorFlow:', tf.__version__)"

# Check TensorFlow.js converter
python -c "import tensorflowjs; print('TensorFlow.js converter available')"
```

## Training Commands

Always activate the virtual environment first:
```bash
source venv/bin/activate
```

### Train a Model
```bash
# Quick check that everything runs (a couple of minutes, learns nothing)
python train_cnn.py --episodes 20 --eval-interval 10 --eval-games 5

# A real run
python train_cnn.py --episodes 5000

# Custom parameters
python train_cnn.py --episodes 2000 --batch-size 64 --save-interval 100
```

Checkpoints land in `models/` every `--save-interval` episodes, and
`--resume models/2048_cnn_model_episode_500.keras` picks up from one.

#### Reading the output

```
Episode 300: Score: 3184.0, MaxTile: 268, Epsilon: 0.1200, Loss: 0.3120, Steps: 62210, Time: 6.30s
  [eval @ 300] mean score 4102 (random 1079), mean max tile 305, best tile 512
```

`Score` is self-play, which includes exploration noise and understates the
agent early on. The line that matters is `[eval @ N]`: greedy games with no
exploration, printed next to the random-play baseline (mean score **1079**,
mean max tile **105**, measured over 300 games). If the eval score is not
pulling away from 1079, training is not working.

At the end of the run both players are scored:

```
Final evaluation:
  lookahead   : mean score ..., mean max tile ...
  policy head : mean score ..., mean max tile ...   <- what the browser plays
  random      : mean score 1079, mean max tile 105
```

The lookahead player is the trained agent; the policy head is the distilled
single-forward-pass version the browser runs. Expect the policy head to trail
the lookahead somewhat - that gap is the cost of not searching in the browser.

#### How long it takes

Roughly 4-8 seconds per episode on a modern CPU (episodes get longer as the
agent improves), and about 5x faster on a T4 GPU. So ~1000 episodes is an hour
or two on CPU, overnight for 5000+. Progress is visible well before
convergence: the eval score should clear the random baseline within a few
hundred episodes.

Training is checkpointed, so stopping and resuming later is fine.

### Evaluate a Checkpoint

```bash
python evaluate_model.py --model models/2048_cnn_model_final.keras --games 100
```

Plays greedy games with the lookahead agent, with the distilled policy head
(what the browser runs), and with uniformly random moves, and prints the max
tile distribution for each. Use this rather than the self-play score to judge
whether a checkpoint is any good.

### Convert Model for Web Deployment
```bash
# Convert trained model to TensorFlow.js format and drop it into the frontend
python convert_to_tfjs.py --model models/2048_cnn_model_final.keras --copy-to-frontend

# Smaller download for hosting: float16 halves the size with no measurable
# change in play; uint8 quarters it and changes roughly 1 move in 30.
python convert_to_tfjs.py --model models/2048_cnn_model_final.keras \
    --precision float16 --copy-to-frontend
```

The converter rebuilds the trained network under `tf_keras` (Keras 2) before
handing it to the TensorFlow.js converter, because tfjs-layers cannot read
Keras 3 topology - see `build_export_model` in `model.py`. It verifies the
rebuilt copy predicts exactly what the trained model predicts before writing
anything out.

### Run Tests

Each test file is a standalone script (there is no pytest suite):

```bash
python test_game_engine.py   # Game logic verification
python test_integration.py   # Engine <-> model compatibility
python test_trainer.py       # Trainer behaviour
python test_training.py      # Training pipeline validation
python test_memory.py        # Memory leak detection
```

## How the training works

The agent learns by **afterstate TD(0)**, the standard formulation for 2048.

A move has two halves: the player slides and merges (fully deterministic), then
the game drops a random tile. The board in between is the *afterstate*, and it
is the only part of the transition the agent controls. Valuing afterstates
instead of states keeps the spawn randomness out of the value estimate.

- **Acting**: play `argmax over legal a of [ reward(s, a) + γ·V(afterstate(s, a)) ]`
  — one ply of lookahead over the four moves, scored by the value head.
- **Learning**: `V(s'ₜ) ← max over a of [ reward(sₜ₊₁, a) + γ·V(afterstate(sₜ₊₁, a)) ]`,
  computed with a target network, and zero when the game has ended.
- **Policy head**: trained to reproduce the move the lookahead chose.

The browser runs the same lookahead — it has the game engine and the value
head, and the four afterstates go through the network in one batched call, so
the search is essentially free. The policy head is a distilled fallback for a
single-forward-pass player; both are scored separately at the end of training,
and on a measured checkpoint the policy head gave up about 17% of the score
(1242 vs 1489 over 60 games), which is why the browser searches.

`convert_to_tfjs.py` embeds `gamma` and `reward_scale` in the exported model's
metadata so the browser scores afterstates exactly the way training did. If you
train with non-default values, pass the same ones to the converter
(`--gamma`, `--reward-scale`).

Rewards are merge scores divided by `--reward-scale` (1000 by default), which
keeps the value function around O(1).

### What this replaced

The original loop selected moves with `argmax` over the policy head, and trained
that head with plain cross-entropy against the action it had just taken. Reward
only entered the *value* head's loss, and the value head was never consulted
when picking a move. No reward signal could reach action selection, so the
policy just reinforced its own past choices. Measured over 120 episodes with
exploration annealed to 0.05, it scored **858** against the random baseline's
**1079** — training made it worse than random, and more episodes would not have
helped.

## Files

- `train_cnn.py` - Training CLI: run loop, evaluation, checkpoints, plots
- `trainer.py` - CNNTrainer: the learning algorithm and replay buffer
- `evaluate_model.py` - Score a checkpoint against the random baseline
- `convert_to_tfjs.py` - Model conversion for web deployment
- `model.py` - CNN model architecture (and the Keras 2 export copy)
- `game_engine.py` - 2048 game logic, afterstates, and board encoding
- `requirements.txt` - Python dependencies
- `test_*.py` - Unit and integration tests

## Virtual Environment Best Practices

1. **Always activate before working:**
   ```bash
   source venv/bin/activate
   ```

2. **Check if activated:**
   - Your prompt should show `(venv)`
   - `which python` should point to `venv/bin/python`

3. **Deactivate when done:**
   ```bash
   deactivate
   ```

4. **Never commit venv/ directory:**
   - Already in `.gitignore`
   - Others should create their own venv

5. **Update requirements.txt when adding packages:**
   ```bash
   pip freeze > requirements.txt
   ```

## Troubleshooting

### "ImportError: No module named 'tensorflow'"
```bash
# Check if venv is activated
echo $VIRTUAL_ENV

# If not activated
source venv/bin/activate

# Reinstall dependencies
pip install -r requirements.txt
```

### "Command not found: python"
```bash
# Use python3 explicitly
python3 -m venv venv
source venv/bin/activate
python3 -m pip install -r requirements.txt
```

### GPU Not Detected
```bash
# Check GPU availability
python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

## For Google Colab

If you prefer using Google Colab for GPU training:

1. Runtime → Change runtime type → T4 GPU
2. `!pip install -r requirements.txt`
3. `!python train_cnn.py --colab --episodes=5000`

The `--colab` flag turns on progress plots and periodic memory reporting.
Mixed precision is enabled automatically when a GPU is present. 