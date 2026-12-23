# 2048 CNN Model Conversion Guide

This guide provides multiple solutions for converting your trained Keras model (`2048_cnn_model_final.keras`) to TensorFlow.js format for use in the frontend.

## Problem Overview

Your trained model uses a custom `Game2048CNN` class with dual output heads (value and policy). The main challenges are:

1. **Python 3.13 Compatibility**: Stable TensorFlow versions don't support Python 3.13 yet
2. **Custom Model Class**: Your model needs the `Game2048CNN` class to be imported during conversion
3. **TensorFlow.js Dependencies**: The converter has specific version requirements

## 🛠️ Available Solutions

### Solution 1: Docker-Based Conversion (Recommended)

**Best for**: Anyone with Docker installed (most reliable)

**Advantages**:
- ✅ Isolated environment with known-good versions
- ✅ No conflicts with existing Python setup
- ✅ Reproducible results
- ✅ Automatic cleanup

**Requirements**: Docker Desktop installed and running

```bash
cd training
python docker_convert.py
```

**What it does**:
1. Creates a Docker container with Python 3.11
2. Installs compatible TensorFlow versions
3. Loads your custom model with `Game2048CNN` class
4. Converts to TensorFlow.js with 16-bit quantization
5. Copies results to `frontend/public/model/`

---

### Solution 2: Google Colab (Cloud-Based)

**Best for**: Users without Docker or having local Python issues

**Advantages**:
- ✅ No local setup required
- ✅ Pre-configured environment
- ✅ Free to use
- ✅ Download converted files directly

**Steps**:
1. Open the notebook: `training/colab_convert.ipynb`
2. Upload to Google Colab
3. Upload your `2048_cnn_model_final.keras` and `model.py` files
4. Run all cells
5. Download the converted model ZIP file
6. Extract to `frontend/public/model/`

**Direct Colab Link**: Upload `colab_convert.ipynb` to [Google Colab](https://colab.research.google.com/)

---

### Solution 3: Conda Environment (Local Fix)

**Best for**: Users with Miniconda/Anaconda installed

**Advantages**:
- ✅ Local solution
- ✅ Clean environment management
- ✅ Uses compatible Python version

**Requirements**: Conda/Miniconda installed

```bash
cd training
python conda_convert.py
```

**What it does**:
1. Creates a new conda environment with Python 3.11
2. Installs compatible TensorFlow and TensorFlow.js versions
3. Runs the conversion in the isolated environment
4. Copies results to frontend

---

### Solution 4: Manual PyEnv Setup (Advanced)

**Best for**: Advanced users who want to keep local control

**Steps**:
```bash
# Install Python 3.11 with pyenv
pyenv install 3.11.8
pyenv virtualenv 3.11.8 tfjs-convert
pyenv activate tfjs-convert

# Install compatible packages
pip install tensorflow==2.15.0 tensorflowjs==4.15.0 numpy==1.24.3

# Convert the model
cd training
python -c "
import tensorflow as tf
import tensorflowjs as tfjs
from model import Game2048CNN

model = tf.keras.models.load_model(
    'models/2048_cnn_model_final.keras',
    custom_objects={'Game2048CNN': Game2048CNN}
)

tfjs.converters.save_keras_model(
    model, 'tfjs_manual', 
    quantization_bytes=2, 
    strip_debug_ops=True
)
"

# Copy to frontend
cp -r tfjs_manual/* ../frontend/public/model/
```

---

## 🔍 Model Architecture Details

Your `Game2048CNN` model has:
- **Input**: `[1, 4, 4, 16]` (one-hot encoded 4x4 board)
- **Outputs**: 
  - Value head: `[1, 1]` (estimated board value)
  - Policy head: `[1, 4]` (move probabilities)
- **Parameters**: ~2.6M (≈10MB)
- **Architecture**: 3 Conv2D layers + 2 Dense layers + dual heads

## ✅ Verification Steps

After conversion, verify your model works:

1. **Check file structure**:
   ```
   frontend/public/model/
   ├── model.json          # Model architecture
   ├── weights.bin         # Model weights (or group1-shard*.bin files)
   └── (optional metadata files)
   ```

2. **Check model.json format**:
   ```json
   {
     "format": "layers-model",
     "generatedBy": "TensorFlow.js Converter",
     "convertedBy": "...",
     "modelTopology": { ... },
     "weightsManifest": [ ... ]
   }
   ```

3. **Test in browser**:
   - Start your Next.js dev server: `npm run dev`
   - Open the game in browser
   - Click "Start AI" button
   - Check browser console for loading messages

## 🐛 Troubleshooting

### Model Loading Errors

**Error**: "Failed to fetch model.json"
- **Solution**: Ensure files are in `public/model/` directory
- **Check**: Model files have correct permissions

**Error**: "Model validation failed"
- **Solution**: Check if conversion completed successfully
- **Check**: Model.json contains proper architecture

**Error**: "Custom object Game2048CNN not found"
- **Solution**: This shouldn't happen in TensorFlow.js, but indicates conversion issue
- **Fix**: Re-run conversion with proper custom_objects parameter

### Frontend Integration Issues

**Error**: "Prediction failed"
- **Check**: Model outputs match expected format (value, policy)
- **Debug**: Enable verbose logging in browser console

**Error**: "Invalid board encoding"
- **Check**: Game board format matches expected 4x4 array
- **Verify**: One-hot encoding logic is correct

### Performance Issues

**Issue**: Model loads slowly
- **Solution**: Use quantization (`quantization_bytes=2` or `1`)
- **Alternative**: Use model compression

**Issue**: High memory usage
- **Solution**: Ensure proper tensor disposal in prediction code
- **Check**: No memory leaks in TensorFlow.js operations

## 📊 Expected Output Sizes

After conversion, expect these file sizes:

| Quantization | Total Size | Quality |
|-------------|------------|---------|
| None        | ~40-50MB   | Highest |
| 16-bit (2)  | ~20-25MB   | High    |
| 8-bit (1)   | ~10-15MB   | Good    |

**Recommendation**: Use 16-bit quantization (default in scripts) for best size/quality balance.

## 🚀 Next Steps

1. **Choose your conversion method** based on your setup
2. **Run the conversion** following the specific solution steps
3. **Verify the files** are in `frontend/public/model/`
4. **Test the integration** in your game
5. **Check performance** and adjust quantization if needed

## 🆘 Getting Help

If you encounter issues:

1. **Check the conversion logs** for specific error messages
2. **Verify your model file** is not corrupted (should be ~50MB)
3. **Test with Docker solution** as the most reliable option
4. **Check frontend console** for model loading errors

The Docker solution has the highest success rate and should work in most environments.

## 🔗 Additional Resources

- [TensorFlow.js Converter Documentation](https://github.com/tensorflow/tfjs/tree/master/tfjs-converter)
- [Docker Installation Guide](https://docs.docker.com/get-docker/)
- [Google Colab](https://colab.research.google.com/)
- [Miniconda Installation](https://docs.conda.io/en/latest/miniconda.html) 