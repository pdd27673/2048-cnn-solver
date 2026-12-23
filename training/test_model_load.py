#!/usr/bin/env python3
"""
Simple test to verify the 2048 CNN model can be loaded
"""

import os
import sys

def test_model_loading():
    print("🧪 Testing Model Loading")
    print("=" * 40)
    
    # Check if model file exists
    model_path = "models/2048_cnn_model_final.keras"
    if not os.path.exists(model_path):
        print(f"❌ Model file not found: {model_path}")
        return False
    
    model_size = os.path.getsize(model_path) / (1024 * 1024)
    print(f"📂 Model file found: {model_path} ({model_size:.1f} MB)")
    
    # Test TensorFlow import
    try:
        import tensorflow as tf
        print(f"✅ TensorFlow version: {tf.__version__}")
    except ImportError as e:
        print(f"❌ TensorFlow not available: {e}")
        return False
    
    # Test custom model class import
    try:
        from model import Game2048CNN
        print("✅ Game2048CNN class imported successfully")
    except ImportError as e:
        print(f"❌ Failed to import Game2048CNN: {e}")
        return False
    
    # Test model loading
    try:
        print("🔄 Loading model...")
        model = tf.keras.models.load_model(
            model_path,
            custom_objects={'Game2048CNN': Game2048CNN}
        )
        print("✅ Model loaded successfully!")
        
        # Print model info
        print(f"📊 Parameters: {model.count_params():,}")
        print(f"📐 Input shape: {model.input_shape}")
        print(f"📤 Output shapes: {[output.shape for output in model.outputs]}")
        
        # Test prediction
        import numpy as np
        test_input = np.random.rand(1, 4, 4, 16).astype(np.float32)
        print("🔄 Testing prediction...")
        predictions = model.predict(test_input, verbose=0)
        print(f"✅ Prediction successful: {len(predictions)} outputs")
        
        if len(predictions) == 2:
            value, policy = predictions
            print(f"   Value output: {value.shape}")
            print(f"   Policy output: {policy.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Model loading failed: {e}")
        return False

def check_tensorflowjs():
    print("\n🌐 Checking TensorFlow.js Converter")
    print("=" * 40)
    
    try:
        import tensorflowjs as tfjs
        print(f"✅ TensorFlow.js version: {tfjs.__version__}")
        
        # Check if converter is available
        from tensorflowjs.converters import save_keras_model
        print("✅ Keras converter available")
        return True
        
    except ImportError as e:
        print(f"❌ TensorFlow.js not available: {e}")
        return False

def main():
    print("🚀 2048 CNN Model Environment Test")
    print("=" * 50)
    
    model_ok = test_model_loading()
    tfjs_ok = check_tensorflowjs()
    
    print("\n📋 Summary")
    print("=" * 20)
    
    if model_ok and tfjs_ok:
        print("🎉 Environment is ready for conversion!")
        print("💡 You can run the existing conversion scripts")
        
        # Try a simple conversion test
        print("\n🧪 Testing conversion...")
        try:
            import tensorflow as tf
            import tensorflowjs as tfjs
            from model import Game2048CNN
            
            model = tf.keras.models.load_model(
                "models/2048_cnn_model_final.keras",
                custom_objects={'Game2048CNN': Game2048CNN}
            )
            
            # Test conversion to a temporary directory
            tfjs.converters.save_keras_model(
                model, "test_conversion", 
                quantization_bytes=2
            )
            
            # Check if files were created
            if os.path.exists("test_conversion/model.json"):
                print("✅ Test conversion successful!")
                
                # Calculate size
                total_size = 0
                for file in os.listdir("test_conversion"):
                    file_path = os.path.join("test_conversion", file)
                    if os.path.isfile(file_path):
                        total_size += os.path.getsize(file_path)
                
                print(f"📦 Converted size: {total_size / (1024*1024):.1f} MB")
                
                # Cleanup
                import shutil
                shutil.rmtree("test_conversion")
                print("🗑️  Cleaned up test files")
                
                print("\n🎯 Ready to convert to frontend!")
                print("Run: python -c \"")
                print("import tensorflow as tf")
                print("import tensorflowjs as tfjs")
                print("from model import Game2048CNN")
                print("model = tf.keras.models.load_model('models/2048_cnn_model_final.keras', custom_objects={'Game2048CNN': Game2048CNN})")
                print("tfjs.converters.save_keras_model(model, '../frontend/public/model', quantization_bytes=2)")
                print("\"")
                
            else:
                print("❌ Test conversion failed - no model.json created")
                
        except Exception as e:
            print(f"❌ Test conversion failed: {e}")
    
    elif model_ok:
        print("⚠️  Model loads but TensorFlow.js not available")
        print("💡 Try: pip install tensorflowjs==4.15.0")
        
    else:
        print("❌ Environment has issues")
        print("💡 Recommended solutions:")
        print("   1. Use Google Colab (colab_convert.ipynb)")
        print("   2. Install Docker and use docker_convert.py")
        print("   3. Install Conda and use conda_convert.py")

if __name__ == "__main__":
    main() 