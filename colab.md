# 2048 CNN Training Guide - Google Colab T4 GPU

This comprehensive guide covers training a CNN model to play 2048 using Google Colab's T4 GPU. The training uses self-play reinforcement learning with optimizations specifically for T4 GPU performance.

## 📋 Table of Contents

- [Quick Start](#quick-start)
- [Colab Setup](#colab-setup)
- [Training Configuration](#training-configuration)
- [GPU Optimizations](#gpu-optimizations)
- [Monitoring Training](#monitoring-training)
- [Model Performance](#model-performance)
- [Troubleshooting](#troubleshooting)
- [Advanced Configuration](#advanced-configuration)

## 🚀 Quick Start

### Step 1: Open Google Colab
1. Go to [Google Colab](https://colab.research.google.com/)
2. Create a new notebook or upload your training files

### Step 2: Enable T4 GPU
```python
# Check if GPU is available
import tensorflow as tf
print("GPU Available: ", tf.config.list_physical_devices('GPU'))
```

**To enable GPU:**
1. Runtime → Change runtime type
2. Hardware accelerator → T4 GPU
3. Save

### Step 3: Verify and Install Dependencies

**Note**: Google Colab comes with TensorFlow pre-installed, but sometimes needs verification:

```bash
# First, check what's already installed
!python -c "import tensorflow as tf; print('TensorFlow version:', tf.__version__); print('GPU Available:', tf.config.list_physical_devices('GPU'))"

# If TensorFlow is missing or you get import errors, install/upgrade:
!pip install --upgrade tensorflow
!pip install tensorflowjs==4.13.0
!pip install matplotlib numpy

# Verify installation
!python -c "import tensorflow as tf; import tensorflowjs as tfjs; print('✅ TensorFlow:', tf.__version__); print('✅ TensorFlow.js:', tfjs.__version__); print('✅ GPU Available:', len(tf.config.list_physical_devices('GPU')) > 0)"
```

### Step 4: Clone Repository (if needed)
```bash
# Clone your repository
!git clone https://github.com/yourusername/2048-cnn-solver.git
%cd 2048-cnn-solver/training
```

### Step 5: Start Training
```bash
# Basic training with Colab optimizations
!python train_cnn.py --colab --episodes 10000

# Advanced training with custom parameters
!python train_cnn.py --colab --episodes 15000 --batch-size 128 --learning-rate 0.001 --save-interval 500
```

## ⚙️ Colab Setup

### Runtime Configuration

**Recommended Colab Settings:**
- **Hardware accelerator**: T4 GPU
- **Runtime shape**: Standard
- **RAM**: High RAM (if available)

### Environment Setup

```python
# Cell 1: Environment check and setup
import os
import sys
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from datetime import datetime

# Check GPU
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    print(f"✅ GPU detected: {gpus[0].name}")
    # Configure GPU memory growth
    try:
        tf.config.experimental.set_memory_growth(gpus[0], True)
        print("✅ GPU memory growth enabled")
    except:
        print("⚠️  GPU memory growth setup failed")
else:
    print("❌ No GPU detected - training will be slow!")

# Check available RAM
!cat /proc/meminfo | head -3
```

```python
# Cell 2: Install and verify dependencies
!pip install -q tensorflow==2.14.0 tensorflowjs==4.13.0 matplotlib

# Verify installation
import tensorflow as tf
import tensorflowjs as tfjs
print(f"TensorFlow version: {tf.__version__}")
print(f"TensorFlow.js version: {tfjs.__version__}")
```

### File Upload (Alternative to Git Clone)

```python
# Upload training files to Colab
from google.colab import files
import zipfile

# Option 1: Upload zip file
uploaded = files.upload()
for filename in uploaded.keys():
    with zipfile.ZipFile(filename, 'r') as zip_ref:
        zip_ref.extractall('/content/')

# Option 2: Upload individual files
# Upload train_cnn.py, game_engine.py, model.py
```

## 🏋️ Training Configuration

### Default T4 Optimized Settings

The training script comes with optimized defaults for T4 GPU:

```python
# Default configuration optimized for T4
{
    "episodes": 15000,           # Training episodes
    "batch_size": 128,           # Optimal for T4 memory
    "learning_rate": 0.001,      # Stable learning rate
    "memory_size": 200000,       # Replay buffer size
    "epsilon_decay": 300000,     # Exploration decay steps
    "save_interval": 500,        # Checkpoint frequency
    "colab_mode": True          # Colab optimizations
}
```

### Command Line Options

```bash
# Training parameters
--episodes 15000              # Number of training episodes
--batch-size 128             # Batch size (128 optimal for T4)
--learning-rate 0.001        # Learning rate
--memory-size 200000         # Replay memory size
--epsilon-decay 300000       # Steps for epsilon decay
--save-interval 500          # Episodes between saves

# Platform options
--colab                      # Enable Colab optimizations
--save-tfjs                  # Save TensorFlow.js model
--no-tfjs                    # Skip TensorFlow.js conversion

# Resume training
--resume path/to/model.keras # Resume from checkpoint
```

### Training Examples

```bash
# Quick training (2 hours on T4)
!python train_cnn.py --colab --episodes 5000 --save-interval 250

# Standard training (4-6 hours on T4)
!python train_cnn.py --colab --episodes 10000 --save-interval 500

# Extended training (8-12 hours on T4)
!python train_cnn.py --colab --episodes 20000 --save-interval 1000

# High-performance training
!python train_cnn.py --colab --episodes 15000 --batch-size 256 --learning-rate 0.0005
```

## 🚀 GPU Optimizations

### T4 GPU Specific Features

The training script includes several T4-specific optimizations:

#### 1. Mixed Precision Training
```python
# Automatically enabled for T4
policy = tf.keras.mixed_precision.Policy('mixed_float16')
tf.keras.mixed_precision.set_global_policy(policy)
```

**Benefits:**
- 1.6x faster training
- 50% less GPU memory usage
- No loss in model accuracy

#### 2. GPU Memory Growth
```python
# Prevents GPU memory allocation errors
for gpu in tf.config.experimental.list_physical_devices('GPU'):
    tf.config.experimental.set_memory_growth(gpu, True)
```

#### 3. Optimized Batch Size
- **128**: Optimal for T4 memory (15GB)
- **256**: For experienced users with memory optimization
- **64**: Fallback for memory issues

#### 4. tf.function Compilation
```python
@tf.function
def train_step(states, actions, rewards, next_states, dones):
    # Compiled for GPU execution
    with tf.GradientTape() as tape:
        # Training logic here
        pass
```

### Performance Benchmarks

**Expected T4 Performance:**
- **Episodes/hour**: 600-800 episodes
- **Training time**: 
  - 5,000 episodes: ~2 hours
  - 10,000 episodes: ~4-5 hours
  - 15,000 episodes: ~6-8 hours
- **Memory usage**: 8-12GB GPU memory
- **Batch processing**: 40-60ms per batch

## 📊 Monitoring Training

### Real-time Training Output

```
Episode 0: Score: 324.2, MaxTile: 64.0, Confidence: 0.251, Epsilon: 1.0000, Loss: 0.0000, Time: 1.23s
Episode 10: Score: 892.5, MaxTile: 128.0, Confidence: 0.342, Epsilon: 0.9997, Loss: 0.8521, Time: 0.98s
Episode 50: Score: 1456.8, MaxTile: 256.0, Confidence: 0.445, Epsilon: 0.9983, Loss: 0.6234, Time: 0.87s
  Memory usage: 6400/200000 (3.2%)
  Best so far - Score: 2048, Max Tile: 512
```

**Metrics Explained:**
- **Score**: Average game score (last 10 episodes)
- **MaxTile**: Highest tile achieved (last 10 episodes)
- **Confidence**: AI prediction confidence (0-1)
- **Epsilon**: Exploration rate (1.0=random, 0.05=mostly learned)
- **Loss**: Training loss (should decrease over time)
- **Time**: Episode duration in seconds

### Training Plots

The script automatically generates training plots in Colab:

```python
# Plots are generated every 500 episodes
# - Episode Scores
# - Max Tiles Achieved  
# - Exploration Rate (Epsilon)
# - AI Confidence
# - Episode Length (Moves)
# - Memory Buffer Usage
```

### Saving and Checkpoints

**Automatic Saves:**
- Model checkpoints: Every 500 episodes (configurable)
- Training statistics: JSON format with all metrics
- TensorFlow.js models: For web deployment

**Files Created:**
```
models/
├── 2048_cnn_model_episode_500.keras
├── 2048_cnn_model_episode_500_metadata.json
├── 2048_cnn_model_episode_500_tfjs/
│   ├── model.json
│   └── group1-shard1of1.bin
└── training_stats_episode_500.json
```

## 🎯 Model Performance

### Performance Targets

**Training Milestones:**

| Episodes | Expected Score | Max Tile | AI Confidence | Notes |
|----------|---------------|----------|---------------|-------|
| 1,000    | 1,000-2,000   | 256-512  | 0.3-0.4      | Learning basics |
| 5,000    | 3,000-5,000   | 512-1024 | 0.5-0.6      | Good strategies |
| 10,000   | 5,000-8,000   | 1024-2048| 0.6-0.7      | Strong play |
| 15,000   | 7,000-12,000  | 2048-4096| 0.7-0.8      | Expert level |

### Success Indicators

**Good Training Signs:**
- ✅ Scores steadily increasing
- ✅ Epsilon decreasing (exploration → exploitation)
- ✅ Loss decreasing and stabilizing
- ✅ Confidence increasing over time
- ✅ Max tiles progressing: 64→128→256→512→1024→2048

**Warning Signs:**
- ⚠️  Scores plateauing early (< 1000 after 2000 episodes)
- ⚠️  Loss increasing or highly unstable
- ⚠️  Confidence not improving (stuck around 0.25)
- ⚠️  GPU memory errors

### Model Evaluation

```python
# Quick model evaluation in Colab
from game_engine import Game2048Engine
from model import create_model
import numpy as np

# Load trained model
model = tf.keras.models.load_model('models/2048_cnn_model_final.keras')

# Test on 100 games
scores = []
max_tiles = []

for i in range(100):
    game = Game2048Engine()
    while not game.is_game_over():
        state = encode_board(game.board)
        _, policy = model.predict(np.expand_dims(state, 0), verbose=0)
        
        valid_moves = game.get_valid_moves()
        masked_policy = np.full(4, -np.inf)
        for move in valid_moves:
            masked_policy[move] = policy[0][move]
        
        action = np.argmax(masked_policy)
        game.move(action)
    
    scores.append(game.score)
    max_tiles.append(game.get_max_tile())

print(f"Average Score: {np.mean(scores):.1f}")
print(f"Average Max Tile: {np.mean(max_tiles):.0f}")
print(f"Best Score: {max(scores)}")
print(f"2048 Success Rate: {sum(1 for tile in max_tiles if tile >= 2048) / 100 * 100:.1f}%")
```

## 🔧 Troubleshooting

### Common Issues and Solutions

#### 1. GPU Memory Errors
```
ResourceExhaustedError: OOM when allocating tensor
```

**Solutions:**
```bash
# Reduce batch size
!python train_cnn.py --colab --batch-size 64

# Reduce memory buffer
!python train_cnn.py --colab --memory-size 100000

# Enable memory growth (automatic in script)
```

#### 2. Training Too Slow
```
Episodes taking > 2 seconds each
```

**Solutions:**
```bash
# Verify GPU is being used
!nvidia-smi

# Check T4 is selected
# Runtime → Change runtime type → T4 GPU

# Reduce episode length
# (automatically limited to 2000 moves in script)
```

#### 3. Poor Learning Performance
```
Scores not improving after 5000 episodes
```

**Solutions:**
```bash
# Increase learning rate
!python train_cnn.py --colab --learning-rate 0.002

# Extend epsilon decay
!python train_cnn.py --colab --epsilon-decay 500000

# Check model architecture in model.py
```

#### 4. Colab Disconnection
```
Runtime disconnected during training
```

**Prevention:**
```python
# Keep Colab active
import time
from IPython.display import display, Javascript

def keep_alive():
    display(Javascript('''
        function ClickConnect(){
            console.log("Working"); 
            document.querySelector("colab-connect-button").click()
        }
        setInterval(ClickConnect,60000)
    '''))

keep_alive()
```

**Recovery:**
```bash
# Resume from last checkpoint
!python train_cnn.py --colab --resume models/2048_cnn_model_episode_2000.keras
```

### Error Messages

#### TensorFlow Not Available Error
```
TensorFlow not available. Running in limited mode.
```

**Solutions:**
```bash
# 1. Restart runtime and reinstall
# Runtime → Restart Runtime
!pip install --upgrade tensorflow

# 2. Check Python environment
!which python
!python --version

# 3. Force reinstall TensorFlow
!pip uninstall tensorflow -y
!pip install tensorflow==2.14.0

# 4. Verify installation
!python -c "import tensorflow as tf; print('Success! TensorFlow version:', tf.__version__)"
```

#### TensorFlow.js Conversion Errors
```
# Skip TensorFlow.js conversion if it fails
!python train_cnn.py --colab --no-tfjs
```

#### Module Import Errors
```python
# Ensure all files are in the correct directory
!ls -la
# Should see: train_cnn.py, game_engine.py, model.py
```

#### Mixed Precision Warnings
```
# These warnings are normal with mixed precision:
# "AutoGraph could not transform <lambda>"
# Can be safely ignored
```

## ⚡ Advanced Configuration

### Custom Model Architecture

Edit `model.py` to customize the CNN architecture:

```python
def create_model():
    # Larger model for better performance
    model = Game2048CNN(
        conv_filters=[512, 512, 512],  # More filters
        dense_units=[1024, 512],       # Larger dense layers
        dropout_rate=0.3               # Regularization
    )
    return model
```

### Hyperparameter Tuning

```python
# Advanced training configurations
configs = [
    # Conservative
    {"lr": 0.0005, "batch_size": 64, "epsilon_decay": 500000},
    
    # Aggressive  
    {"lr": 0.002, "batch_size": 256, "epsilon_decay": 200000},
    
    # Balanced
    {"lr": 0.001, "batch_size": 128, "epsilon_decay": 300000},
]

for config in configs:
    !python train_cnn.py --colab \
        --learning-rate {config["lr"]} \
        --batch-size {config["batch_size"]} \
        --epsilon-decay {config["epsilon_decay"]} \
        --episodes 5000
```

### Multi-Session Training

```python
# Train across multiple Colab sessions
session_configs = [
    {"episodes": 5000, "save_prefix": "session1"},
    {"episodes": 5000, "save_prefix": "session2", "resume": "models/2048_cnn_model_final.keras"},
    {"episodes": 5000, "save_prefix": "session3", "resume": "models/2048_cnn_model_final.keras"},
]

for config in session_configs:
    command = f"!python train_cnn.py --colab --episodes {config['episodes']}"
    if "resume" in config:
        command += f" --resume {config['resume']}"
    print(f"Running: {command}")
```

### Performance Monitoring

```python
# Advanced monitoring in Colab
import psutil
import GPUtil

def print_system_stats():
    # CPU usage
    print(f"CPU Usage: {psutil.cpu_percent()}%")
    
    # Memory usage
    memory = psutil.virtual_memory()
    print(f"RAM Usage: {memory.percent}% ({memory.used // 1024**3}GB/{memory.total // 1024**3}GB)")
    
    # GPU usage
    try:
        gpus = GPUtil.getGPUs()
        if gpus:
            gpu = gpus[0]
            print(f"GPU Usage: {gpu.load * 100:.1f}%")
            print(f"GPU Memory: {gpu.memoryUsed}MB/{gpu.memoryTotal}MB ({gpu.memoryUtil * 100:.1f}%)")
    except:
        print("GPU info not available")

# Monitor during training
import threading
import time

def monitor_loop():
    while True:
        print_system_stats()
        time.sleep(60)  # Every minute

monitor_thread = threading.Thread(target=monitor_loop, daemon=True)
monitor_thread.start()
```

## 📁 File Management

### Downloading Models

```python
# Download trained models from Colab
from google.colab import files

# Download final model
files.download('models/2048_cnn_model_final.keras')

# Download TensorFlow.js model (zip first)
!zip -r tfjs_model.zip models/2048_cnn_model_final_tfjs/
files.download('tfjs_model.zip')

# Download training statistics
files.download('training_stats_episode_15000.json')
```

### Google Drive Integration

```python
# Mount Google Drive for persistent storage
from google.colab import drive
drive.mount('/content/drive')

# Save models to Drive
!cp -r models/ /content/drive/MyDrive/2048_models/

# Load models from Drive
!cp -r /content/drive/MyDrive/2048_models/ models/
```

## 🎉 Success Metrics

### Training Complete Checklist

- ✅ **15,000+ episodes completed**
- ✅ **Average score > 5,000**
- ✅ **Max tile ≥ 1024 consistently**
- ✅ **AI confidence > 0.6**
- ✅ **Loss stabilized < 0.5**
- ✅ **TensorFlow.js model exported**
- ✅ **Training plots generated**
- ✅ **Models downloaded from Colab**

### Next Steps

1. **Deploy to Frontend**: Copy TensorFlow.js model to `frontend/public/model/`
2. **Test Integration**: Verify model works in the web interface
3. **Performance Tuning**: Optimize for real-time gameplay
4. **Documentation**: Update README with model performance stats

## 💡 Tips for Best Results

### Training Strategy
- **Start small**: Begin with 5,000 episodes to verify setup
- **Monitor closely**: Watch for learning progression
- **Save frequently**: Use smaller save intervals during initial training
- **Resume training**: Continue from best checkpoints

### Resource Management
- **Use T4 efficiently**: Batch size 128 is optimal
- **Monitor memory**: Keep GPU memory < 80%
- **Save to Drive**: Prevent data loss from disconnections
- **Download regularly**: Backup important checkpoints

### Performance Optimization
- **Mixed precision**: Always enabled for T4
- **Batch efficiency**: Avoid very small or very large batches
- **Memory growth**: Prevents allocation errors
- **Compiled training**: tf.function provides significant speedup

---

**Happy Training! 🚀**

For issues or questions, check the troubleshooting section or review the training logs for specific error messages.