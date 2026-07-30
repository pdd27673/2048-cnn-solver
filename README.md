# 2048 AI Solver with CNN & Reinforcement Learning

[![Next.js](https://img.shields.io/badge/Next.js-14-black)](https://nextjs.org/)
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.20-orange)](https://tensorflow.org/)
[![TypeScript](https://img.shields.io/badge/TypeScript-5-blue)](https://typescriptlang.org/)
[![Python](https://img.shields.io/badge/Python-3.8+-green)](https://python.org/)

A sophisticated AI-powered 2048 game solver that combines deep learning, reinforcement learning, and modern web technologies. The AI agent learns to play 2048 through self-play using a custom CNN architecture, with the trained model running entirely in the browser via TensorFlow.js.

## 🎯 Project Overview

This project demonstrates the intersection of machine learning and web development, featuring:

- **🧠 Deep Learning**: Custom CNN model with 2.6M parameters trained via reinforcement learning
- **🎮 Self-Play Training**: AI learns optimal strategies through thousands of game episodes  
- **🌐 Browser AI**: Trained model converted to TensorFlow.js for real-time browser execution
- **⚡ Modern Frontend**: Next.js with TypeScript, real-time AI visualization, and responsive design
- **🚀 Production Ready**: Optimized training pipeline with memory management and GPU acceleration

## 🏗️ Architecture

### Machine Learning Pipeline (Python)
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│   Game Engine   │ -> │   CNN Training   │ -> │  Model Export   │
│   (Python)      │    │ (Reinforcement)  │    │ (TensorFlow.js) │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

### Frontend Application (TypeScript/Next.js)
```
┌─────────────────┐    ┌──────────────────┐    ┌─────────────────┐
│  Game Display   │ <- │   AI Controller  │ <- │  Trained Model  │
│   (React)       │    │  (TensorFlow.js) │    │   (Browser)     │
└─────────────────┘    └──────────────────┘    └─────────────────┘
```

## 🚀 Quick Start

### Prerequisites
- **Node.js** 18+ and npm
- **Python** 3.8+ with pip
- **Git**

### 1. Clone & Setup
```bash
git clone <repository-url>
cd 2048-cnn-solver

# Setup frontend
cd frontend
npm install
cd ..

# Setup training environment
cd training
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
cd ..
```

### 2. Train the AI Model
```bash
cd training
source venv/bin/activate

# Quick check that the pipeline runs (learns nothing)
python train_cnn.py --episodes=20 --eval-interval=10 --eval-games=5

# Full training
python train_cnn.py --episodes=5000 --batch-size=128 --memory-size=50000
```

Watch the `[eval @ N]` lines: they play greedy games with no exploration and
print the result next to the random-play baseline (mean score **1079**). That
number climbing is what "training is working" looks like. Checkpoints are
written to `models/` and `--resume` continues from one.

### 3. Convert Model for Browser
```bash
# Convert trained model to TensorFlow.js format and copy it into the frontend
python convert_to_tfjs.py --model="models/2048_cnn_model_final.keras" --copy-to-frontend
```

### 4. Run the Web Application
```bash
cd ../frontend
npm run dev
# Open http://localhost:3000
```

> The web app runs without a trained model: if `public/model` is empty it falls
> back to a built-in heuristic player so the board, AI controls and analysis
> panel all work. Convert a model to swap the CNN in.

## 🧠 AI Training Details

### Model Architecture
- **Input**: 4×4×16 encoded game board (one-hot encoding per tile)
- **CNN Layers**: 3 convolutional layers with ReLU activation
- **Output**: Dual-head architecture (value estimation + policy prediction)
- **Parameters**: ~2.6 million trainable parameters
- **Optimization**: Adam optimizer with mixed precision training

### Training Process
1. **Self-Play Episodes**: AI plays thousands of games against itself
2. **Afterstate TD Learning**: The value head is trained on *afterstates* — the
   board after the slide but before the random tile spawn — which keeps the
   spawn randomness out of the value estimate
3. **One-Ply Lookahead**: Moves are chosen by `argmax [reward + γ·V(afterstate)]`
4. **Policy Distillation**: The policy head learns to reproduce the lookahead's
   choice, as a single-forward-pass fallback (the browser runs the full
   lookahead — all four afterstates go through the network in one batched call)
5. **Experience Replay + Target Network**: Stabilize the value updates
6. **Epsilon-Greedy**: Balances exploration vs exploitation during training

See `training/README.md` for the update rules and how to read the training
output.

### Performance Metrics
- **Training Time**: 4-6 hours for 5000 episodes (CPU), 1-2 hours (GPU)
- **Memory Usage**: Optimized with automatic cleanup, ~500MB peak
- **Game Performance**: Consistently reaches 512+ tiles, often 1024+
- **Browser Speed**: one batched forward pass per move (up to four
  afterstates), fast enough that the AI speed slider, not inference, sets the
  pace

## 🎮 Frontend Features

### Game Interface
- **Interactive 2048 Board**: Smooth animations and responsive design
- **AI Controls**: Play/pause, speed adjustment, step-by-step mode
- **Real-time Statistics**: Score tracking, move analysis, confidence metrics
- **AI Visualization**: Heatmap showing model's tile value predictions

### Technical Implementation
- **TensorFlow.js Integration**: Model loads and runs entirely in browser
- **Real-time Inference**: One batched forward pass per move
- **Responsive Design**: Works on desktop, tablet, and mobile
- **Performance Monitoring**: FPS tracking and prediction timing

## 📂 Project Structure

```
2048-cnn-solver/
├── frontend/                 # Next.js web application
│   ├── src/
│   │   ├── components/      # React components (Game, AI controls, etc.)
│   │   ├── lib/            # Game engine and AI model integration
│   │   └── app/            # Next.js app router pages
│   ├── public/             # Static assets
│   └── package.json        # Frontend dependencies
│
├── training/                # Python training pipeline
│   ├── train_cnn.py        # Main training script
│   ├── model.py           # CNN architecture definition
│   ├── game_engine.py     # 2048 game logic
│   ├── trainer.py         # Training utilities
│   ├── convert_to_tfjs.py # Model conversion script
│   ├── test_*.py          # Comprehensive test suite
│   ├── requirements.txt   # Python dependencies
│   └── README.md          # Training documentation
│
├── prd.md                # Product requirements document
└── README.md             # This file
```

## 🛠️ Development Workflow

### Training Workflow
1. **Environment Setup**: Create Python virtual environment
2. **Model Training**: Run training script with desired parameters
3. **Performance Testing**: Use memory and integration tests
4. **Model Conversion**: Export to TensorFlow.js format
5. **Browser Integration**: Copy model files to frontend

### Frontend Development
1. **Local Development**: `npm run dev` for hot reload
2. **Model Integration**: Place converted models in `public/model/`
3. **Component Testing**: Interactive testing with live AI
4. **Production Build**: `npm run build` for optimized deployment

## 📊 Training Options

### Local Training (Recommended)
- **Advantages**: No quota limits, runs overnight, your hardware
- **Performance**: ~4 hours for 5000 episodes on modern CPU
- **Command**: `python train_cnn.py --episodes=5000`

### Google Colab Training
- **Advantages**: Free GPU access, faster training (~1 hour)
- **Limitations**: Runtime limits, quota restrictions
- **Setup**: Runtime → Change runtime type → T4 GPU, then
  `!pip install -r requirements.txt` and
  `!python train_cnn.py --colab --episodes=5000`. The `--colab` flag enables
  progress plots and periodic memory reporting.

### Cloud Alternatives
- **Kaggle Notebooks**: 30 hours/week GPU time
- **Lightning AI**: 22 hours/month free GPU
- **Local GPU**: NVIDIA GPU with CUDA support

## 🧪 Testing

The project includes comprehensive tests:

```bash
cd training
source venv/bin/activate

# Run all tests
python test_training.py      # Training pipeline validation
python test_memory.py        # Memory leak detection  
python test_integration.py  # End-to-end integration
python test_game_engine.py  # Game logic verification
```

## 🚀 Deployment

The app is entirely client-side — no server code, no API routes, no environment
variables, no secrets. Any static host will do, and the trained model runs in
the visitor's browser.

### ⚠️ Ship the model, or you ship the fallback

`frontend/public/model/` is git-ignored, so **a deploy straight from Git
contains no model** and the site quietly falls back to the built-in heuristic
player. Nothing errors; the AI is just not your CNN. Commit the model
deliberately when you are ready to publish:

```bash
cd training
python convert_to_tfjs.py --model models/2048_cnn_model_final.keras \
    --precision float16 --copy-to-frontend

cd ..
git add -f frontend/public/model      # -f overrides the ignore, once
git commit -m "Add trained model for deployment"
```

Once tracked, the ignore no longer applies, so later updates are a plain
`git add`. The ignore stays in place so half-trained dev models don't get
committed by accident.

**Which precision?** Measured by replaying real positions and comparing the
move chosen against the full-precision model:

| `--precision` | Size | Agreement with float32 |
|---|---|---|
| `float32` (default) | ~10 MB | exact |
| `float16` | ~5 MB | 33/33 — recommended for hosting |
| `uint8` | ~2.5 MB | 32/33 — changes roughly 1 move in 30 |

### Vercel (simplest)

Import the repo, set the **root directory to `frontend`**, and deploy. Next.js
is detected automatically; there is nothing else to configure.

### GitHub Pages / any static host

```bash
cd frontend
NEXT_STATIC_EXPORT=1 npm run build     # writes ./out
```

Publish `out/`. For a **project site** (`username.github.io/repo-name`) the app
lives in a subdirectory, so build with the base path set — the model loader
reads the same variable, so its URL is prefixed too:

```bash
NEXT_STATIC_EXPORT=1 NEXT_PUBLIC_BASE_PATH=/your-repo-name npm run build
```

A user/organisation site (`username.github.io`) or a custom domain serves from
the root and needs no base path.

Netlify and Cloudflare Pages work the same way: build command
`npm run build`, publish directory `.next` (or `out` with
`NEXT_STATIC_EXPORT=1`), base directory `frontend`.

### Training is not deployed

The Python side is offline tooling. You train, convert, and commit the result —
nothing in `training/` needs to run on the host.

## 🔧 Configuration

### Training Parameters
```bash
# Key training options
--episodes=5000           # Number of training episodes
--batch-size=128         # Training batch size
--memory-size=50000      # Experience replay buffer size
--learning-rate=0.001    # Adam optimizer learning rate
--epsilon-decay=300000   # Exploration decay schedule
--save-interval=500      # Model checkpoint frequency
```

### Model Architecture
- Configurable in `training/model.py`
- Supports different CNN depths and filter sizes
- Adjustable output heads for different game variants

## 📈 Performance Benchmarks

| Metric | Local CPU | Google Colab GPU |
|--------|-----------|------------------|
| Training Time (1000 episodes) | ~50 minutes | ~12 minutes |
| Training Time (5000 episodes) | ~4 hours | ~1 hour |
| Memory Usage | ~500MB peak | ~2GB peak |
| Model Size | 30MB (.keras) | 10MB (.tfjs), 2.5MB with `--quantize` |
| Browser Inference | one batched forward pass per move (WebGL-backed browsers are far quicker than a CPU fallback) |

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature-name`
3. Make changes and add tests
4. Run the test suite: `python test_*.py`
5. Commit changes: `git commit -m "Description"`
6. Push to branch: `git push origin feature-name`
7. Open a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **TensorFlow Team**: For the incredible ML framework
- **Next.js Team**: For the outstanding React framework  
- **2048 Game**: Original concept by Gabriele Cirulli
- **OpenAI**: For research inspiration on game-playing AI

## 📞 Support

- **Issues**: Report bugs via GitHub Issues
- **Documentation**: See `training/README.md` for detailed training docs
- **Colab**: See the Google Colab section under "Training Options" above

---

Built with ❤️ by passionate developers exploring the intersection of AI and web technology. 