# Neural Networks from Scratch

A hands-on journey into neural networks, from mathematical foundations and automatic differentiation to building and training neural networks from scratch.

The goal of this repository is to develop a deep understanding of how neural networks work internally: understanding the mathematics, implementing the algorithms, experimenting with different architectures, and eventually building modern deep-learning models.

Rather than relying entirely on high-level frameworks, this journey focuses on understanding the underlying concepts before using abstractions such as PyTorch.

---

## Table of Contents

- [Learning Roadmap](#learning-roadmap)
  - [Notebook Directory](#notebook-directory)
  - [Stage 01 — Mathematical Neuron](#stage-01--mathematical-neuron)
  - [Stage 02 — Automatic Differentiation & Micrograd](#stage-02--automatic-differentiation--micrograd)
  - [Stage 03 — Multilayer Perceptron (MLP)](#stage-03--multilayer-perceptron-mlp)
  - [Stage 04 — Optimization & Neural Network Training](#stage-04--optimization--neural-network-training)
  - [Stage 05 — Neural Networks from Scratch with NumPy](#stage-05--neural-networks-from-scratch-with-numpy)
  - [Stage 06 — Neural Networks with PyTorch](#stage-06--neural-networks-with-pytorch)
  - [Stage 07 — Convolutional Neural Networks (CNN)](#stage-07--convolutional-neural-networks-cnn)
  - [Stage 08 — Sequence Models & Transformers](#stage-08--sequence-models--transformers)
- [Learning Methodology](#learning-methodology)
- [Teaching Principles](#teaching-principles)
- [Curriculum and Repository Rules](#curriculum-and-repository-rules)
- [Planned Repository Structure](#planned-repository-structure)
- [Final Goal](#final-goal)

---

## Learning Roadmap

The curriculum is organized into **8 progressive stages and 15 focused Colab notebooks**. Each stage builds upon the previous one, while supporting notebooks give substantial implementations and related topics enough room.

The eight stages form the fixed learning roadmap. The 15 notebooks represent the planned physical organization of that roadmap.

### Notebook Directory

All practical notebooks live under [`notebooks/`](notebooks/), organized into numbered stage directories. Each stage has a corresponding theory document under [`theory/`](theory/), using the same stage number.

| Stage | Notebook | Theory | Main Focus |
|---|---|---|---|
| 01 | [01_mathematical_neuron](notebooks/01_mathematical_neuron/01_mathematical_neuron.ipynb) | [01_mathematical_neuron.md](theory/01_mathematical_neuron.md) | Mathematical foundations of a neuron |
| 02A | [02_automatic_differentiation](notebooks/02_automatic_differentiation/02_automatic_differentiation.ipynb) | [02_automatic_differentiation.md](theory/02_automatic_differentiation.md) | Derivatives, chain rule and backpropagation |
| 02B | [02_micrograd_engine](notebooks/02_automatic_differentiation/02_micrograd_engine.ipynb) | [02_automatic_differentiation.md](theory/02_automatic_differentiation.md) | Building an automatic differentiation engine |
| 03 | [03_multilayer_perceptron](notebooks/03_multilayer_perceptron/03_multilayer_perceptron.ipynb) | [03_multilayer_perceptron.md](theory/03_multilayer_perceptron.md) | Building and understanding an MLP |
| 04 | [04_optimization_and_training](notebooks/04_optimization_and_training/04_optimization_and_training.ipynb) | [04_optimization_and_training.md](theory/04_optimization_and_training.md) | Optimizing and training neural networks |
| 05A | [05_numpy_fundamentals](notebooks/05_neural_networks_with_numpy/05_numpy_fundamentals.ipynb) | [05_neural_networks_with_numpy.md](theory/05_neural_networks_with_numpy.md) | NumPy, arrays and vectorized operations |
| 05B | [05_neural_network_from_scratch](notebooks/05_neural_networks_with_numpy/05_neural_network_from_scratch.ipynb) | [05_neural_networks_with_numpy.md](theory/05_neural_networks_with_numpy.md) | Manual backpropagation and a complete NumPy network |
| 06A | [06_pytorch_fundamentals](notebooks/06_neural_networks_with_pytorch/06_pytorch_fundamentals.ipynb) | [06_neural_networks_with_pytorch.md](theory/06_neural_networks_with_pytorch.md) | PyTorch tensors, autograd and modules |
| 06B | [06_model_training_and_evaluation](notebooks/06_neural_networks_with_pytorch/06_model_training_and_evaluation.ipynb) | [06_neural_networks_with_pytorch.md](theory/06_neural_networks_with_pytorch.md) | Training workflows and model evaluation |
| 07A | [07_cnn_fundamentals](notebooks/07_convolutional_neural_networks/07_cnn_fundamentals.ipynb) | [07_convolutional_neural_networks.md](theory/07_convolutional_neural_networks.md) | Image representation and convolution mathematics |
| 07B | [07_cnn_implementation](notebooks/07_convolutional_neural_networks/07_cnn_implementation.ipynb) | [07_convolutional_neural_networks.md](theory/07_convolutional_neural_networks.md) | CNN architectures and practical implementation |
| 08A | [08_rnn_lstm_gru](notebooks/08_sequence_models_and_transformers/08_rnn_lstm_gru.ipynb) | [08_sequence_models_and_transformers.md](theory/08_sequence_models_and_transformers.md) | Recurrent neural networks |
| 08B | [08_embeddings_and_language_models](notebooks/08_sequence_models_and_transformers/08_embeddings_and_language_models.ipynb) | [08_sequence_models_and_transformers.md](theory/08_sequence_models_and_transformers.md) | Tokenization, embeddings and language models |
| 08C | [08_attention_mechanism](notebooks/08_sequence_models_and_transformers/08_attention_mechanism.ipynb) | [08_sequence_models_and_transformers.md](theory/08_sequence_models_and_transformers.md) | Attention and self-attention |
| 08D | [08_transformers_and_gpt](notebooks/08_sequence_models_and_transformers/08_transformers_and_gpt.ipynb) | [08_sequence_models_and_transformers.md](theory/08_sequence_models_and_transformers.md) | Transformer architecture and a small GPT |

> Notebook links will become active as the corresponding Colab notebooks are created and committed to the repository. Theory documents exist for all eight stages; only Stage 01 is currently written, while the others are placeholders.

---

## Stage 01 — Mathematical Neuron

**Status:** Complete

**Notebook:** `notebooks/01_mathematical_neuron/01_mathematical_neuron.ipynb`

**Theory:** [theory/01_mathematical_neuron.md](theory/01_mathematical_neuron.md)

**Objective:** Understand the mathematical foundations of an artificial neuron and how it processes information.

**Topics:**

- [x] Biological vs Artificial Neurons — brief explicit comparison
- [x] Inputs, Weights and Bias
- [x] Weighted Summation
- [x] Activation Functions
  - [x] Sigmoid
  - [x] ReLU
  - [x] Tanh
  - [x] Linear
- [x] Forward Propagation
- [x] Mathematical Representation of a Neuron
- [x] Implementing a Single Neuron in Python
- [x] Understanding Neuron Outputs

**Additional introductory concepts already explored** (prior exposure only, not a substitute for completing Stage 02):

- [x] Squared Error / Loss — introductory exposure
- [x] Derivatives and Gradients — introductory exposure
- [x] Chain Rule — introductory exposure
- [x] Gradient Descent — introductory exposure
- [x] Weight Updates — introductory exposure
- [x] Analytical vs Numerical Gradients — introductory exposure
- [x] Gradient Flow and Local Gradients — introductory exposure
- [x] Gradient Accumulation — introductory exposure
- [x] Computational Graphs — introductory exposure
- [x] Backpropagation — introductory exposure
- [x] Value Class — introductory exposure

---

## Stage 02 — Automatic Differentiation & Micrograd

### 02A. Automatic Differentiation

**Notebook:** `notebooks/02_automatic_differentiation/02_automatic_differentiation.ipynb`

**Theory:** [theory/02_automatic_differentiation.md](theory/02_automatic_differentiation.md) (placeholder)

**Objective:** Develop a solid mathematical understanding of derivatives, gradients and backpropagation before implementing an automatic differentiation engine.

**Topics:**

- [x] Derivatives and Gradients — deeper understanding
- [ ] Chain Rule
- [ ] Computational Graphs
- [ ] Gradient Flow
- [ ] Local Derivatives
- [ ] Backpropagation Fundamentals
- [ ] Automatic Differentiation
- [ ] Understanding how gradients propagate through a computation

### 02B. Micrograd Engine

**Notebook:** `notebooks/02_automatic_differentiation/02_micrograd_engine.ipynb`

**Objective:** Implement a small automatic differentiation engine and understand how its components work together.

**Topics:**

- [ ] Building a `Value` Class
- [ ] Tracking values and their operation history
- [ ] Operator Overloading
- [ ] Addition and Multiplication Gradients
- [ ] Power and Other Mathematical Operations
- [ ] Building Computational Graphs Dynamically
- [ ] Implementing Backward Operations
- [ ] Topological Sorting
- [ ] Backward Pass Implementation
- [ ] Gradient Accumulation
- [ ] Understanding the Autograd Engine
- [ ] Gradient Verification
- [ ] Building a Micrograd-like Autograd Engine

---

## Stage 03 — Multilayer Perceptron (MLP)

**Notebook:** `notebooks/03_multilayer_perceptron/03_multilayer_perceptron.ipynb`

**Theory:** [theory/03_multilayer_perceptron.md](theory/03_multilayer_perceptron.md) (placeholder)

**Objective:** Extend the mathematical neuron into a complete multilayer neural network and understand how information flows through it.

**Topics:**

- [ ] Single Neuron vs Multiple Neurons
- [ ] Layers and Network Architecture
- [ ] Fully Connected Layers
- [ ] Forward Propagation Through Multiple Layers
- [ ] Weights and Biases in MLP
- [ ] Hidden Layers
- [ ] Activation Functions in Hidden Layers
- [ ] Output Layers
- [ ] Building an MLP
- [ ] Understanding Network Parameters
- [ ] Multi-class Classification
- [ ] Logits
- [ ] Softmax Activation
- [ ] Numerically Stable Softmax
- [ ] Cross-Entropy Loss
- [ ] Model Predictions
- [ ] Understanding Network Outputs

---

## Stage 04 — Optimization & Neural Network Training

**Notebook:** `notebooks/04_optimization_and_training/04_optimization_and_training.ipynb`

**Theory:** [theory/04_optimization_and_training.md](theory/04_optimization_and_training.md) (placeholder)

**Objective:** Understand how neural networks learn by minimizing loss and updating their parameters.

**Topics:**

**Loss Functions**

- [ ] Mean Squared Error (MSE)
- [ ] Binary Cross-Entropy
- [ ] Categorical Cross-Entropy

**Gradient-Based Optimization**

- [ ] Gradient Descent
- [ ] Learning Rate
- [ ] Parameter Updates
- [ ] Epochs and Iterations
- [ ] Training Loops
- [ ] Batch Gradient Descent
- [ ] Stochastic Gradient Descent (SGD)
- [ ] Mini-batch Gradient Descent

**Advanced Optimizers**

- [ ] Momentum
- [ ] RMSProp
- [ ] Adam Optimizer
- [ ] Adaptive Learning Rates

**Initialization and Learning-Rate Control**

- [ ] Weight Initialization
- [ ] Xavier Initialization
- [ ] He Initialization
- [ ] Learning Rate Scheduling

**Generalization and Regularization**

- [ ] Train, Validation and Test Splits
- [ ] Overfitting and Underfitting
- [ ] Bias-Variance Tradeoff
- [ ] Regularization
- [ ] L1 and L2 Regularization
- [ ] Weight Decay
- [ ] Dropout
- [ ] Early Stopping

**Numerical Stability**

- [ ] Log-Sum-Exp
- [ ] Numerical stability in loss and probability calculations

---

## Stage 05 — Neural Networks from Scratch with NumPy

### 05A. NumPy Fundamentals

**Notebook:** `notebooks/05_neural_networks_with_numpy/05_numpy_fundamentals.ipynb`

**Theory:** [theory/05_neural_networks_with_numpy.md](theory/05_neural_networks_with_numpy.md) (placeholder)

**Objective:** Build the array and matrix-operation foundations needed to implement neural networks efficiently with NumPy.

**Topics:**

- [ ] NumPy Fundamentals for Deep Learning
- [ ] Arrays, Vectors and Matrices
- [ ] Matrix Operations
- [ ] Array Shapes and Dimensions
- [ ] Broadcasting
- [ ] Matrix Multiplication
- [ ] Vectorization
- [ ] Data Preprocessing
- [ ] Data Normalization
- [ ] Vectorized Forward Propagation
- [ ] Layer-wise Computation

### 05B. Neural Network from Scratch

**Notebook:** `notebooks/05_neural_networks_with_numpy/05_neural_network_from_scratch.ipynb`

**Objective:** Implement and train a complete neural network using NumPy, including manual matrix-based backpropagation.

**Topics:**

**Forward Propagation**

- [ ] Vectorized Forward Propagation in a Complete Network
- [ ] Layer-wise Computation
- [ ] Activation Functions
- [ ] Output Layer Computation

**Backpropagation**

- [ ] Manual Backpropagation
- [ ] Matrix-based Gradient Calculation
- [ ] Weight Gradients
- [ ] Bias Gradients
- [ ] Chain Rule in Matrix Form
- [ ] Numerical Gradient Checking

**Complete Implementation and Experimentation**

- [ ] Building a Neural Network with NumPy
- [ ] Loss Calculation
- [ ] Parameter Updates
- [ ] Mini-batch Training
- [ ] Training Loop
- [ ] MNIST Dataset
- [ ] Handwritten Digit Classification
- [ ] Model Evaluation
- [ ] Debugging Neural Network Implementations

---

## Stage 06 — Neural Networks with PyTorch

### 06A. PyTorch Fundamentals

**Notebook:** `notebooks/06_neural_networks_with_pytorch/06_pytorch_fundamentals.ipynb`

**Theory:** [theory/06_neural_networks_with_pytorch.md](theory/06_neural_networks_with_pytorch.md) (placeholder)

**Objective:** Understand PyTorch's tensor system, automatic differentiation and neural-network building blocks.

**Topics:**

**PyTorch Fundamentals**

- [ ] Introduction to PyTorch
- [ ] Tensors
- [ ] Tensor Creation
- [ ] Tensor Operations
- [ ] Tensor Shapes and Dimensions
- [ ] Broadcasting
- [ ] Matrix Operations

**Automatic Differentiation**

- [ ] PyTorch Autograd
- [ ] Computational Graphs
- [ ] `requires_grad`
- [ ] `backward()`
- [ ] Gradient Inspection
- [ ] Gradient Management

**Building Neural Networks**

- [ ] `nn.Module`
- [ ] `nn.Linear`
- [ ] Activation Layers
- [ ] Loss Functions
- [ ] Optimizers
- [ ] Model Architecture

### 06B. Model Training and Evaluation

**Notebook:** `notebooks/06_neural_networks_with_pytorch/06_model_training_and_evaluation.ipynb`

**Objective:** Build practical training workflows and evaluate trained models reliably.

**Topics:**

**Training Pipeline**

- [ ] Dataset and DataLoader
- [ ] Custom Datasets
- [ ] Training Loops
- [ ] Validation Loops
- [ ] Evaluation Mode
- [ ] Optimizer Steps
- [ ] Gradient Zeroing

**Model Management and Hardware**

- [ ] Saving and Loading Models
- [ ] Model Checkpointing
- [ ] GPU Acceleration
- [ ] CPU vs GPU

**Evaluation and Practical Deep Learning**

- [ ] Model Evaluation
- [ ] Accuracy
- [ ] Precision
- [ ] Recall
- [ ] F1 Score
- [ ] Confusion Matrix
- [ ] Reproducibility
- [ ] Training Best Practices
- [ ] Experimentation and Debugging

---

## Stage 07 — Convolutional Neural Networks (CNN)

### 07A. CNN Fundamentals

**Notebook:** `notebooks/07_convolutional_neural_networks/07_cnn_fundamentals.ipynb`

**Theory:** [theory/07_convolutional_neural_networks.md](theory/07_convolutional_neural_networks.md) (placeholder)

**Objective:** Understand how neural networks process images and extract spatial features through convolutional operations.

**Topics:**

**Computer Vision Foundations**

- [ ] Introduction to Computer Vision
- [ ] Image Representation
- [ ] Pixels and Channels
- [ ] Image Dimensions
- [ ] Grayscale and RGB Images

**Convolution Fundamentals**

- [ ] Convolution Operation
- [ ] Filters and Kernels
- [ ] Stride
- [ ] Padding
- [ ] Feature Maps
- [ ] Output Dimension Calculation
- [ ] Multiple Channels
- [ ] Multiple Filters

**CNN Architecture**

- [ ] Convolutional Layers
- [ ] Pooling Layers
- [ ] Max Pooling
- [ ] Average Pooling
- [ ] Flattening
- [ ] Fully Connected Layers
- [ ] CNN Architecture and Data Flow

### 07B. CNN Implementation

**Notebook:** `notebooks/07_convolutional_neural_networks/07_cnn_implementation.ipynb`

**Objective:** Implement, train and evaluate CNN models, and understand techniques used in practical computer vision.

**Topics:**

**CNN Training Techniques**

- [ ] Batch Normalization
- [ ] Dropout
- [ ] Data Augmentation

**Architectures and Transfer Learning**

- [ ] Common CNN Architectures
- [ ] Residual Connections
- [ ] ResNet
- [ ] Transfer Learning
- [ ] Fine-tuning Pretrained Models

**Implementation and Evaluation**

- [ ] Building CNNs with PyTorch
- [ ] Image Classification
- [ ] Training and Evaluation
- [ ] CNN Performance Evaluation

---

## Stage 08 — Sequence Models & Transformers

### 08A. RNN, LSTM and GRU

**Notebook:** `notebooks/08_sequence_models_and_transformers/08_rnn_lstm_gru.ipynb`

**Theory:** [theory/08_sequence_models_and_transformers.md](theory/08_sequence_models_and_transformers.md) (placeholder)

**Objective:** Understand how neural networks process sequential data and preserve information across time steps.

**Topics:**

- [ ] Sequential Data
- [ ] Recurrent Neural Networks (RNN)
- [ ] Hidden States
- [ ] Recurrent Computation
- [ ] Backpropagation Through Time (BPTT)
- [ ] Vanishing Gradients
- [ ] Exploding Gradients
- [ ] Long Short-Term Memory (LSTM)
- [ ] Gates in LSTM
- [ ] Gated Recurrent Units (GRU)
- [ ] Gradient Clipping

### 08B. Embeddings and Language Models

**Notebook:** `notebooks/08_sequence_models_and_transformers/08_embeddings_and_language_models.ipynb`

**Objective:** Understand how text is represented numerically and how language models learn to predict tokens.

**Topics:**

- [ ] Introduction to Language Models
- [ ] Tokenization
- [ ] Character-level Language Models
- [ ] Subword Tokenization
- [ ] Byte Pair Encoding (BPE)
- [ ] Word Embeddings
- [ ] Embedding Layers
- [ ] Positional Information
- [ ] Next-token Prediction
- [ ] Language Model Training
- [ ] Training and Evaluating Language Models

### 08C. Attention Mechanism

**Notebook:** `notebooks/08_sequence_models_and_transformers/08_attention_mechanism.ipynb`

**Objective:** Understand attention as a mechanism for relating different positions in a sequence.

**Topics:**

- [ ] Introduction to Attention
- [ ] Self-Attention
- [ ] Query, Key and Value
- [ ] Scaled Dot-Product Attention
- [ ] Attention Weights
- [ ] Multi-Head Attention
- [ ] Causal Masking
- [ ] Positional Encoding

### 08D. Transformers and GPT

**Notebook:** `notebooks/08_sequence_models_and_transformers/08_transformers_and_gpt.ipynb`

**Objective:** Understand the Transformer architecture and build, train and use a small GPT-style language model.

**Topics:**

- [ ] Transformer Architecture
- [ ] Encoder and Decoder
- [ ] Transformer Blocks
- [ ] Feed-Forward Networks
- [ ] Layer Normalization
- [ ] Residual Connections
- [ ] GPT Architecture
- [ ] Decoder-only Transformers
- [ ] Building a Small GPT with PyTorch
- [ ] Training a GPT Model
- [ ] Text Generation
- [ ] Sampling Strategies

---

## Learning Methodology

Every major concept follows the same learning sequence:

1. **Intuition:** Understand what the concept is and why it is needed.
2. **Mathematics:** Derive and understand the underlying equations.
3. **Implementation:** Write Python code step by step.
4. **Experimentation:** Change values and observe the behavior.
5. **Analysis:** Inspect intermediate calculations, gradients and outputs.
6. **Reimplementation:** Rebuild important concepts independently where appropriate.

The emphasis is on understanding rather than simply reproducing tutorial code.

## Teaching Principles

- Learn one concept at a time.
- Ask one guiding question at a time and allow an attempt before revealing the solution.
- Do not dump complete implementations prematurely.
- Explain intermediate calculations.
- Prefer NumPy implementations before PyTorch abstractions where appropriate.
- Keep notes concise and suitable for Colab.
- Do not repeat concepts already understood unnecessarily.
- Do not assume a concept is understood merely because code runs.
- Track topics as pending, partially completed or completed.
- A topic is not complete merely because it has been mentioned; provide the required explanation, implementation and experimentation.

## Curriculum and Repository Rules

- The eight stages and their topic lists form the curriculum's single source of truth.
- The 15 notebooks are the planned organization of the current curriculum.
- Do not silently skip, remove or neglect any listed topic.
- Do not introduce unrelated or unplanned topics midway.
- If a missing prerequisite is genuinely necessary, explain why it is needed and where it belongs before adding it.
- Do not create or split notebooks merely because a notebook is long. The current notebook mapping should remain stable.
- If a structural change becomes genuinely necessary, discuss and approve it before changing the roadmap.
- When a topic is moved or a notebook is reorganized with approval, update this README so the concept remains easy to locate.
- Use the checkboxes to track actual learning progress, not just whether a topic has been introduced.

## Planned Repository Structure

The following tree represents the intended organization of the repository as the curriculum progresses. Notebooks that have not yet been created are planned entries, not missing completed work.

- `notebooks/` contains all practical Jupyter notebooks, organized into numbered stage directories.
- `theory/` contains theoretical Markdown files, organized by matching stage numbers.
- Matching numbers connect each practical notebook to its corresponding theory document.

```text
neural-networks-from-scratch/
│
├── README.md
│
├── notebooks/
│   ├── 01_mathematical_neuron/
│   │   └── 01_mathematical_neuron.ipynb
│   ├── 02_automatic_differentiation/
│   │   ├── 02_automatic_differentiation.ipynb
│   │   └── 02_micrograd_engine.ipynb
│   ├── 03_multilayer_perceptron/
│   │   └── 03_multilayer_perceptron.ipynb
│   ├── 04_optimization_and_training/
│   │   └── 04_optimization_and_training.ipynb
│   ├── 05_neural_networks_with_numpy/
│   │   ├── 05_numpy_fundamentals.ipynb
│   │   └── 05_neural_network_from_scratch.ipynb
│   ├── 06_neural_networks_with_pytorch/
│   │   ├── 06_pytorch_fundamentals.ipynb
│   │   └── 06_model_training_and_evaluation.ipynb
│   ├── 07_convolutional_neural_networks/
│   │   ├── 07_cnn_fundamentals.ipynb
│   │   └── 07_cnn_implementation.ipynb
│   └── 08_sequence_models_and_transformers/
│       ├── 08_rnn_lstm_gru.ipynb
│       ├── 08_embeddings_and_language_models.ipynb
│       ├── 08_attention_mechanism.ipynb
│       └── 08_transformers_and_gpt.ipynb
│
└── theory/
    ├── 01_mathematical_neuron.md
    ├── 02_automatic_differentiation.md
    ├── 03_multilayer_perceptron.md
    ├── 04_optimization_and_training.md
    ├── 05_neural_networks_with_numpy.md
    ├── 06_neural_networks_with_pytorch.md
    ├── 07_convolutional_neural_networks.md
    └── 08_sequence_models_and_transformers.md
```

---

## Final Goal

By completing this journey, the goal is to be able to:

- Explain how artificial neurons and neural networks work.
- Understand derivatives, gradients and backpropagation.
- Build an automatic differentiation engine.
- Build neural networks independently from scratch.
- Implement manual gradient calculations using NumPy.
- Develop, train, debug and evaluate models using PyTorch.
- Understand CNNs and computer vision.
- Understand RNNs, LSTMs and language models.
- Understand attention and Transformer architectures.
- Build and train a small GPT model.
- Generate text and understand the sampling process.

**The ultimate objective is not just to use neural networks, but to understand, implement, debug and build them independently.**
