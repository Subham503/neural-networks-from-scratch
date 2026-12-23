# Neural Networks — Basics

This document explains the theory and reasoning behind the concepts explored in [`01_mathematical_neuron.ipynb`](../notebooks/01_mathematical_neuron/01_mathematical_neuron.ipynb). The notebook contains the full Python implementation, calculations, plots, and experiments. This file focuses on **what each concept means, why it is needed, and how the pieces connect**.

> **Implementation reference:** Refer to `01_mathematical_neuron.ipynb` for the complete code and executed examples. Only small pseudocode sketches are included here.

---

## 1. Biological vs Artificial Neuron

The artificial neuron is inspired by the biological neuron. Each part of the biological cell has a rough mathematical counterpart.

| Biological Neuron | Artificial Neuron |
|---|---|
| Dendrites receive signals from other neurons. | Inputs receive numerical values. |
| Synapses determine the strength of incoming signals. | Weights determine the influence of each input. |
| Cell body processes incoming signals. | Weighted summation combines inputs using weights and bias. |
| Generates an electrical impulse when sufficiently stimulated. | Activation function transforms the weighted sum into an output. |
| Axon transmits signals to other neurons. | Output is passed to the next neuron or layer. |
| Learns through changes in synaptic connections. | Learns by adjusting weights and biases during training. |

**Key difference:**

- **Biological neuron:** A living cell that communicates through electrochemical signals.
- **Artificial neuron:** A mathematical model that processes numerical inputs using weights, bias, and an activation function.

**Key understanding:** Artificial neurons are simplified mathematical abstractions inspired by biological neurons. They do not replicate the complete functioning of the human brain.

## 2. The Artificial Neuron

An artificial neuron is a basic computational unit in a neural network. It receives numerical inputs, assigns importance to them using weights, adds a bias, and transforms the result into an output.

- **Inputs ($x_i$):** Numerical features supplied to the neuron.
- **Weights ($w_i$):** Learnable parameters that control the influence of each input.
- **Bias ($b$):** A learnable offset that shifts the neuron's response.
- **Output:** The value produced after applying the activation function.

A neuron learns by adjusting its weights and bias so that its predictions become more useful for the task.

## 3. Weighted Sum

Before activation, the neuron combines its inputs into a single value called the weighted sum or pre-activation:

$$z = \sum_{i=1}^{n} w_i x_i + b$$

In vector notation:

$$z = \mathbf{w}^{T}\mathbf{x} + b$$

Each input is scaled by its corresponding weight. The bias is then added. The result $z$ is passed to an activation function.

**Intuition:** A larger weight gives an input more influence on the weighted sum. The bias shifts the result even when the inputs are zero.

## 4. Activation Functions

An activation function transforms the weighted sum into the neuron's output. It introduces non-linearity, which allows a neural network to represent relationships more complex than a single linear or affine transformation.

### 4.1 ReLU

The Rectified Linear Unit is defined as:

$$\operatorname{ReLU}(z) = \max(0, z)$$

- Negative inputs become zero.
- Positive inputs remain unchanged.

ReLU is simple and widely used in hidden layers. Its zero output for negative inputs also means its derivative is zero on that side (with a conventional choice at zero).

### 4.2 Sigmoid

The sigmoid function maps any real-valued input into the range between zero and one:

$$\sigma(z) = \frac{1}{1 + e^{-z}}$$

It is useful when an output needs to be interpreted as a value between 0 and 1, such as a binary-classification score.

Its derivative can be written in terms of its output $a$:

$$\frac{da}{dz} = a(1 - a)$$

### 4.3 Tanh

The hyperbolic tangent maps any real-valued input into the range between negative one and one:

$$\tanh(z) = \frac{e^{z} - e^{-z}}{e^{z} + e^{-z}}, \qquad -1 < \tanh(z) < 1$$

- Large positive inputs approach $1$.
- Large negative inputs approach $-1$.
- An input of $0$ produces $0$.

Unlike sigmoid, tanh is **zero-centered**: its output range is symmetric around zero.

| Input ($z$) | $\tanh(z)$ |
|---:|---:|
| -2 | -0.9640 |
| -1 | -0.7616 |
| 0 | 0 |
| 1 | 0.7616 |
| 2 | 0.9640 |

Like sigmoid, tanh flattens out for large $|z|$, so its gradient becomes small there. Its derivative, in terms of its output $a$, is:

$$\frac{da}{dz} = 1 - a^2$$

### 4.4 Linear

The linear activation returns the input unchanged:

$$f(z) = z, \qquad -\infty < f(z) < +\infty$$

- Positive input gives the same positive output.
- Negative input gives the same negative output.
- Zero input gives zero.

Unlike sigmoid, ReLU, and tanh, it does not restrict the output to a particular range. Its derivative is constant:

$$\frac{da}{dz} = 1$$

Because it adds no non-linearity, a layer with linear activation is still just an affine transformation (see 4.6). It is typically used where an unbounded numeric output is needed, such as regression.

### 4.5 Activation Comparison

| Activation | Formula | Output range | Zero-centered | Adds non-linearity |
|---|---|---|---|---|
| ReLU | $\max(0, z)$ | $[0, \infty)$ | No | Yes |
| Sigmoid | $\frac{1}{1+e^{-z}}$ | $(0, 1)$ | No | Yes |
| Tanh | $\frac{e^{z}-e^{-z}}{e^{z}+e^{-z}}$ | $(-1, 1)$ | Yes | Yes |
| Linear | $z$ | $(-\infty, \infty)$ | Yes | No |

### 4.6 Why Non-Linearity Matters

Stacking affine layers without a non-linear activation still results in one affine transformation. In other words, adding more such layers does not by itself allow the network to learn more complex non-linear patterns.

Activation functions break this restriction by introducing non-linearity between transformations.

## 5. From Prediction to Loss

A prediction alone does not tell us how well a neuron is performing. We need a loss function to measure the difference between the prediction and the target.

For a prediction $a$ and target $y$, the notebook uses squared error:

$$L = \frac{1}{2}(a - y)^2$$

The factor $\frac{1}{2}$ makes the derivative simpler:

$$\frac{dL}{da} = a - y$$

The loss provides a quantity that learning can try to minimize. The derivative tells us how the loss changes when the prediction changes.

## 6. Derivatives and the Chain Rule

A derivative measures how sensitive one quantity is to a change in another. In a neuron, the loss depends on the prediction, the prediction depends on the activation, and the activation depends on the weighted sum and parameters.

For a sigmoid neuron:

$$a = \sigma(z)$$

$$\frac{da}{dz} = a(1 - a)$$

The chain rule combines derivatives across these connected relationships. For a weight $w$:

$$\frac{dL}{dw} = \frac{dL}{da} \times \frac{da}{dz} \times \frac{dz}{dw}$$

Since $z = \sum_i w_i x_i + b$, the local derivative with respect to a particular weight is its corresponding input:

$$\frac{dz}{dw_i} = x_i$$

Therefore, the chain rule tells us how a small change in a weight affects the final loss.

**Key idea:** We do not need to differentiate the entire network in one step. We can calculate local derivatives and multiply them along the path.

## 7. Gradient Descent and Weight Updates

Once we know the gradient of the loss with respect to a parameter, we can update that parameter in the direction that reduces the loss.

$$w_{\text{new}} = w - \eta \frac{dL}{dw}$$

Here, $\eta$ is the learning rate. It controls the size of each update.

- A positive gradient means increasing the weight locally increases the loss, so gradient descent decreases the weight.
- A negative gradient means increasing the weight locally decreases the loss, so gradient descent increases the weight.

The same principle applies to other learnable parameters, such as the bias.

**Pseudocode:**

```text
calculate loss
calculate parameter gradients
for each parameter:
    parameter -= learning_rate * gradient
```

Gradient descent is an iterative process: predict, measure loss, calculate gradients, update parameters, and repeat.

## 8. Numerical and Analytical Differentiation

There are two ways used in the notebook to obtain or check derivatives.

- **Analytical differentiation:** Apply derivative rules, such as the chain rule, to calculate the gradient.
- **Numerical differentiation:** Approximate the derivative by evaluating the function at nearby points.

The central-difference approximation is:

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$$

Here, $h$ is a small perturbation. A small $h$ gives a local estimate, but extremely small values can increase floating-point precision errors.

Numerical differentiation is useful as an independent check of an analytical derivative. It is generally more computationally expensive than backpropagation for large models, so it is mainly used for testing.

## 9. Computational Graphs

A computational graph represents a calculation as connected operations.

- **Nodes** represent values or intermediate results.
- **Edges** represent dependencies: which earlier values were used to produce a result.
- **Forward computation** evaluates the operations from inputs toward the final output.
- **Backward computation** propagates gradients from the output toward the inputs.

For example, if $c = a + b$ and $L = c \times d$, the graph records that the final result depends on $c$ and $d$, and that $c$ depends on $a$ and $b$.

The graph makes the dependency structure explicit. That structure is what allows an automatic differentiation engine to work out which local derivatives must be applied.

## 10. Backpropagation and Gradient Flow

Backpropagation calculates how the final output or loss changes with respect to earlier values in the computational graph. It applies the chain rule repeatedly, moving backward from the output.

### 10.1 Forward Pass

The forward pass evaluates each operation in dependency order and stores the resulting values. It produces the final prediction or loss.

### 10.2 Backward Pass

The backward pass starts at the final result and propagates gradients toward the inputs. For a scalar final output $L$, the initial gradient is:

$$\frac{\partial L}{\partial L} = 1$$

Each earlier node receives a gradient based on the operation that produced its child node.

### 10.3 Local Derivatives

A local derivative describes how an operation's immediate output changes with respect to one of its inputs.

For addition:

$$c = a + b$$

$$\frac{\partial c}{\partial a} = 1, \qquad \frac{\partial c}{\partial b} = 1$$

For multiplication:

$$c = a \times b$$

$$\frac{\partial c}{\partial a} = b, \qquad \frac{\partial c}{\partial b} = a$$

### 10.4 Upstream Gradients

An upstream gradient is the gradient arriving at a node from the later operation that depends on it.

The gradient passed to an input is:

$$\text{Input gradient} = \text{Upstream gradient} \times \text{Local derivative}$$

For example, if $c = a \times b$, $a = 4$, $b = 6$, and the incoming gradient at $c$ is $2$:

$$a.\text{grad} = 2 \times 6 = 12$$

$$b.\text{grad} = 2 \times 4 = 8$$

This is the local application of the chain rule.

## 11. Gradient Accumulation

A variable can influence the final output through more than one computational path. Each path contributes a gradient, and all contributions must be added.

Consider:

$$c = a + b, \qquad d = a \times b, \qquad L = c + d$$

With $a = 2$ and $b = 3$, the forward values are $c = 5$, $d = 6$, and $L = 11$.

For $a$, the path through $c$ contributes $1$, while the path through $d$ contributes $3$. Therefore:

$$\frac{\partial L}{\partial a} = 1 + 3 = 4$$

For $b$, the path through $c$ contributes $1$, while the path through $d$ contributes $2$:

$$\frac{\partial L}{\partial b} = 1 + 2 = 3$$

This is why gradient propagation uses accumulation rather than overwriting an existing gradient.

**Pseudocode:**

```text
input.grad += upstream_gradient * local_derivative
```

The `+=` operation preserves contributions from all paths leading to the same variable.

## 12. Building the `Value` Class

The notebook implements a small automatic differentiation engine around a `Value` object. Each object represents a scalar value and stores the information needed to propagate gradients through the graph.

### 12.1 Core Attributes

- **`data`:** The numerical value represented by the object.
- **`grad`:** The gradient accumulated for that value. It starts at zero.
- **`_prev`:** The preceding `Value` objects used to create this value.
- **`_op`:** A label describing the operation that created the value.
- **`_backward`:** A function that applies the local backward rule for this operation. A leaf node has no preceding operation, so its backward function does nothing.

Together, these attributes store both the numerical computation and its history.

### 12.2 Operator Overloading

Operator overloading lets expressions involving `Value` objects behave like ordinary arithmetic while also recording their computational history.

The notebook implements:

- **Addition (`__add__`):** Creates a new result node, records both parents, and defines the local gradients as 1 for each input.
- **Multiplication (`__mul__`):** Creates a new result node, records both parents, and defines each local gradient using the other input's value.

Each operation attaches its own backward function to the result node. When called, that function adds the appropriate gradient contribution to its inputs.

**Pseudocode:**

```text
create result node
record input nodes as parents
define local backward rule
return result node
```

Refer to the notebook for the complete `Value` class implementation.

## 13. Topological Sorting

A computational graph must be traversed in an order that respects its dependencies. A node should receive all gradient contributions from operations that depend on it before its own backward rule is processed.

Topological sorting produces an ordering in which every parent appears before the operation result that depends on it. Backpropagation then traverses this ordering in reverse, starting from the output and moving toward the inputs.

The notebook's `build_topo()` method uses graph traversal and a visited set to build this order. The visited set prevents a shared node from being added repeatedly when multiple paths reach it.

The order of independent input nodes may vary; what matters is that dependencies are respected.

## 14. Automatic Backpropagation

The `backward()` method connects the graph traversal and the local backward rules into one process.

Conceptually, it:

1. Builds the topological ordering from the output node.
2. Sets the output node's gradient to 1.
3. Visits nodes in reverse topological order.
4. Runs each node's local backward function.

**Pseudocode:**

```text
topological_order = build_topology(output)
output.grad = 1

for node in reverse(topological_order):
    node.backward()
```

This turns a sequence of local derivative rules into automatic gradient propagation across the complete recorded graph.

## 15. Multiple-Path Test

The notebook tests gradient accumulation using:

$$L = a \times b + a$$

For $a = 2$ and $b = 3$, the output is $L = 8$.

The variable $a$ affects the output in two ways:

- Through the multiplication, contributing $b = 3$.
- Through the direct addition, contributing $1$.

Thus:

$$\frac{\partial L}{\partial a} = 3 + 1 = 4$$

And:

$$\frac{\partial L}{\partial b} = a = 2$$

This test checks that the automatic differentiation engine adds gradient contributions when a variable appears in multiple places in the expression.

## 16. Gradient Checking

Gradient checking compares gradients produced by the automatic differentiation engine with independently calculated numerical approximations.

For the test expression:

$$f(a, b) = a \times b + a$$

the central-difference method approximates each partial derivative by perturbing one input at a time:

$$\frac{\partial f}{\partial a} \approx \frac{f(a+h, b) - f(a-h, b)}{2h}$$

$$\frac{\partial f}{\partial b} \approx \frac{f(a, b+h) - f(a, b-h)}{2h}$$

The notebook compares these numerical estimates with the gradients from `Value.backward()`. The results are approximately 4 for $a$ and 2 for $b$, matching the analytical gradients.

Small differences are expected because numerical differentiation uses finite precision and an approximation. This check provides evidence that the implemented backward rules work for the tested expression; it does not prove correctness for every possible graph or operation.

## 17. Notebook Outcome

By the end of this notebook, we have studied the mathematical behavior of a single neuron and the foundations of learning through gradients. We then used those ideas to build and test a small scalar automatic differentiation engine.

**Concepts covered:**

- Biological vs artificial neuron comparison.
- Artificial neurons, inputs, weights, and bias.
- Weighted sums and activation functions: ReLU, sigmoid, tanh, and linear.
- Why neural networks need non-linearity.
- Squared-error loss and derivatives.
- The chain rule and gradient descent.
- Numerical and analytical differentiation.
- Computational graphs and gradient flow.
- Forward and backward passes.
- Local derivatives and upstream gradients.
- Gradient accumulation through multiple paths.
- The `Value` class and operator overloading.
- Topological sorting and automatic backpropagation.
- Numerical gradient checking.

**What we have built:** A small automatic differentiation engine that tracks scalar computations, records their dependencies, and propagates gradients backward for addition and multiplication.

**Next step:** Move from individual scalar operations to actual neural-network components, beginning with multiple neurons and layers.

## Implementation

All Python code, cell-by-cell experiments, numerical outputs, and visualizations are in [`01_mathematical_neuron.ipynb`](../notebooks/01_mathematical_neuron/01_mathematical_neuron.ipynb). This Markdown file is the theory companion; use the notebook as the source for implementation details.
