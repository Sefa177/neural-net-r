# 🧠 Neural-Net-R

A zero-dependency Multi-Layer Perceptron (MLP) neural network engine built from scratch in **Pure R** using vectorized matrix operations (`%*%`) and backpropagation.

## ✨ Features
- **Zero External Packages:** Runs strictly on `base R` — no `keras`, `torch`, or `nnet` required.
- **Vectorized Matrix Engine (`src/nn_core.R`):** Fast forward pass and backward propagation using native R matrix algebra.
- **Activation & Loss Functions (`src/activations.R`):** Sigmoid, ReLU, Tanh, and Binary Cross-Entropy / MSE loss tracking.
- **Built-in Training Demos (`examples/`):**
  - `xor_demo.R`: Solves the non-linear XOR problem with live terminal loss visualization.
  - `circle_classifier.R`: Learns non-linear 2D circular decision boundaries and renders an ASCII decision map in the terminal.

## 📂 Project Structure
```text
neural-net-r/
├── README.md
├── .gitignore
├── src/
│   ├── activations.R   # Activation functions & derivatives
│   └── nn_core.R       # Neural network initialization, forward, backprop, train
├── examples/
│   ├── xor_demo.R      # Non-linear XOR logic gate benchmark
│   └── circle_demo.R   # 2D geometric boundary classifier + ASCII plot
└── output/
```

## 🛠️ Quick Start

### Install R (Ubuntu / Debian / Linux Mint)
```bash
sudo apt update && sudo apt install -y r-base
```

### Run Neural Network Demos
```bash
Rscript examples/xor_demo.R
Rscript examples/circle_demo.R
```

## 📄 License
MIT License
