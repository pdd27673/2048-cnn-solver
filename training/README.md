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
# Basic training
python train_cnn.py --episodes 1000

# Training with custom parameters
python train_cnn.py --episodes 2000 --batch-size 64 --save-interval 100
```

### Convert Model for Web Deployment
```bash
# Convert trained model to TensorFlow.js format and drop it into the frontend
python convert_to_tfjs.py --model models/2048_cnn_model_final.keras --copy-to-frontend

# Add --quantize for an 8-bit model (~4x smaller download, slightly less precise)
python convert_to_tfjs.py --model models/2048_cnn_model_final.keras --quantize --copy-to-frontend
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

## Files

- `train_cnn.py` - Main training script
- `convert_to_tfjs.py` - Model conversion for web deployment
- `trainer.py` - CNN trainer class implementation
- `model.py` - CNN model architecture
- `game_engine.py` - 2048 game logic for training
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