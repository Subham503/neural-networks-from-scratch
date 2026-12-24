# Automatic Differentiation — Derivatives and Gradients

This document explains the theory and reasoning behind the concepts explored in [`02_automatic_differentiation.ipynb`](02_automatic_differentiation.ipynb) (Part 02A). The notebook contains the full Python implementation, calculations, plots, and experiments. This file focuses on **what each concept means, why it is needed, and how the pieces connect**.

> **Implementation reference:** Refer to `02_automatic_differentiation.ipynb` for the complete code and executed examples. Only small code sketches are included here.

**Learning objectives:**

- Understand derivatives, partial derivatives, and gradients.
- Understand average and instantaneous rate of change.
- Derive a simple derivative from first principles.
- Approximate derivatives numerically.
- Connect derivatives to neural network optimization.

---

## 1. Why Derivatives?

In machine learning, we want to know how a change in a model parameter (a weight $w$ or a bias $b$) affects the loss $L$. Derivatives and gradients measure exactly that.

Throughout the notebook, one simple loss function is used as the running example:

```python
def loss(w):
    return w ** 2

def derivative(w):
    return 2 * w
```

$$L(w) = w^2$$

Its minimum is at $w = 0$, which makes it easy to see where a derivative should point.

## 2. What is Differentiation?

Differentiation is the mathematical process of finding how a function changes with respect to its input. It measures the rate at which one quantity changes when another quantity changes.

**Key idea:** Differentiation tells us how sensitive a function's output is to changes in its input.

### Observing how a function changes

| Input $w$ | Output $L(w)$ |
|:---:|:---:|
| 1 | 1 |
| 2 | 4 |
| 3 | 9 |
| 4 | 16 |
| 5 | 25 |

Increasing the input by 1 does not produce the same increase in output every time:

- From 1 to 2, the output increases by 3.
- From 2 to 3, the output increases by 5.
- From 3 to 4, the output increases by 7.
- From 4 to 5, the output increases by 9.

So the function's rate of change is **not constant**. Differentiation is the tool for understanding this changing rate.

## 3. Average Rate of Change

The average rate of change measures how much a function's output changes relative to its input over an interval:

$$\text{Average Rate of Change} = \frac{L(w_2) - L(w_1)}{w_2 - w_1}$$

For $L(w) = w^2$ between $w_1 = 2$ and $w_2 = 3$:

$$L(2) = 4, \qquad L(3) = 9$$

$$\frac{L(3) - L(2)}{3 - 2} = \frac{9 - 4}{1} = 5$$

The average rate of change over this interval is **5**. It tells us how much the output changes, on average, for each unit increase in the input.

**Limitation:** an average over an interval says nothing about the rate at exactly one point. That is what the derivative provides.

## 4. Secant Lines and Tangent Lines

| Line | Definition | Slope represents |
|---|---|---|
| **Secant** | Straight line through two distinct points on a curve | Average rate of change between them |
| **Tangent** | Line that touches the curve at one point | Instantaneous rate of change at that point |

The slope of a secant line is:

$$m = \frac{L(w+h) - L(w)}{h}$$

Here, $h$ is the distance between the two input values. As $h$ approaches zero, the second point moves closer to the first, and the secant line approaches the tangent line. This idea is the foundation of the derivative.

**Example at $w = 3$ for $L(w) = w^2$:**

| $h$ | Secant slope |
|---:|---:|
| 1 | 7.0 |
| 0.5 | 6.5 |
| 0.1 | 6.1 |
| → 0 | → 6 (tangent slope) |

### Sign of the derivative

At three points on $L(w) = w^2$:

| Point | Derivative | Meaning |
|---|---:|---|
| $w = -2$ | $L'(-2) = -4$ | Negative: loss **decreases** as the weight increases |
| $w = 0$ | $L'(0) = 0$ | Zero: curve is flat |
| $w = 2$ | $L'(2) = 4$ | Positive: loss **increases** as the weight increases |

A zero derivative here is the minimum, but a zero derivative can also occur at a maximum or other stationary point.

## 5. Derivative Using First Principles

The derivative measures the instantaneous rate of change of a function at a particular input value. It is defined as the limit of the average rate of change:

$$L'(w) = \lim_{h \to 0} \frac{L(w+h) - L(w)}{h}$$

This is known as the **first principle of differentiation**.

**Derivation for $L(w) = w^2$:**

$$L'(w) = \lim_{h\to 0} \frac{(w+h)^2 - w^2}{h}$$

Expand:

$$= \lim_{h\to 0} \frac{w^2 + 2wh + h^2 - w^2}{h}$$

Simplify:

$$= \lim_{h\to 0} \frac{h(2w + h)}{h}$$

Cancel $h$:

$$= \lim_{h\to 0} (2w + h)$$

Apply the limit:

$$\boxed{L'(w) = 2w}$$

Therefore, the derivative of $w^2$ is $2w$.

## 6. Numerical Derivative Approximation

A numerical derivative estimates the derivative using function evaluations at nearby input values. The **forward difference** formula is:

$$L'(w) \approx \frac{L(w+h) - L(w)}{h}$$

- $w$ is the point where we estimate the derivative.
- $h$ is a small positive step size.
- $L(w+h)$ is the function value slightly ahead of $w$.

As $h$ becomes smaller, the approximation generally gets closer to the actual derivative. Unlike analytical differentiation, it does not require deriving the formula directly.

```python
w = 3
for h in [1, 0.1, 0.01, 0.001, 0.0001]:
    slope = (loss(w + h) - loss(w)) / h
    print(f"h = {h:<8} | Derivative = {slope}")
```

> **Important note: step size vs derivative**
>
> - $h$ controls the distance between the two input points.
> - The derivative measures the instantaneous rate of change at a particular point.
>
> At $w = 3$, $L'(3) = 2(3) = 6$. As $h$ becomes smaller, the numerical derivative approaches **6**, not zero.
>
> **Remember:** we make the step size smaller, not the derivative.

## 7. Analytical vs Numerical Derivatives

**Analytical differentiation** uses mathematical rules and definitions to derive the exact derivative.

$$L(w) = w^2 \;\Rightarrow\; L'(w) = 2w \;\Rightarrow\; L'(3) = 6$$

**Numerical differentiation** estimates the derivative using nearby function values. For $w = 3$ and $h = 0.01$:

$$L'(3) \approx \frac{L(3.01) - L(3)}{0.01} = 6.01$$

| Analytical | Numerical |
|---|---|
| Uses mathematical derivation | Uses numerical approximation |
| Gives an exact result for this example | Gives an approximate result |
| Requires a differentiable expression | Requires function evaluations |

Numerical differentiation is useful for **checking** analytical derivatives and for estimating gradients when direct differentiation is difficult.

## 8. Partial Derivatives

When the loss depends on several parameters, a **partial derivative** measures how the loss changes with respect to one parameter while the others stay constant.

$$L(w_1, w_2) = w_1^2 + w_2^2$$

$$\frac{\partial L}{\partial w_1} = 2w_1, \qquad \frac{\partial L}{\partial w_2} = 2w_2$$

The notebook checks this numerically at $(w_1, w_2) = (3, 4)$ with $h = 0.0001$, nudging one variable at a time:

```python
def loss_2d(w1, w2):
    return w1**2 + w2**2

dL_dw1 = (loss_2d(w1 + h, w2) - loss_2d(w1, w2)) / h
dL_dw2 = (loss_2d(w1, w2 + h) - loss_2d(w1, w2)) / h
```

Results are approximately $6$ and $8$, matching $2w_1 = 6$ and $2w_2 = 8$.

## 9. Gradient and its Magnitude

A **gradient** is a vector of all the partial derivatives. At $(w_1, w_2) = (3, 4)$:

$$\nabla L = \begin{bmatrix} \dfrac{\partial L}{\partial w_1} \\[6pt] \dfrac{\partial L}{\partial w_2} \end{bmatrix} = \begin{bmatrix} 6 \\ 8 \end{bmatrix}, \qquad \|\nabla L\| = \sqrt{6^2 + 8^2} = 10$$

- The gradient points in the direction of **steepest increase**. The opposite direction gives the steepest local decrease.
- Its **magnitude** tells us how steep the loss is in that direction.

```python
gradient = np.array([dL_dw1, dL_dw2])
print("Magnitude:", np.linalg.norm(gradient))
```

**Why this matters:** gradient descent (see the first README) moves parameters opposite to the gradient. The gradient is the signal that says which way to move and how steep the loss is.

## 10. Notebook Outcome

By the end of this notebook, we have built the calculus foundation needed for training: how to measure sensitivity of a loss to a parameter, how to derive that sensitivity exactly, and how to approximate and check it numerically.

**Concepts covered:**

- Differentiation as sensitivity of output to input.
- Average rate of change vs instantaneous rate of change.
- Secant lines and tangent lines.
- Positive, negative, and zero derivatives.
- Derivative from first principles (limit definition).
- Forward-difference numerical derivative and the role of step size $h$.
- Analytical vs numerical differentiation.
- Partial derivatives.
- Gradient vector and its magnitude.

**Summary notes:**

- A **derivative** tells us how sensitive the loss is to one parameter.
- It is the limit of the secant slope as $h \to 0$.
- **Numerical derivatives** approximate it and are useful for checking analytical results.
- A **gradient** collects the partial derivatives for all parameters.

**Next step:** use derivatives and gradients as the base for automatic differentiation (the rest of notebook 02).

## Implementation

All Python code, cell-by-cell experiments, numerical outputs, and visualizations are in [`02_automatic_differentiation.ipynb`](02_automatic_differentiation.ipynb). This Markdown file is the theory companion; use the notebook as the source for implementation details.

---

## Status

🚧 **In progress.** This README covers Part 02A (derivatives and gradients). The automatic differentiation / micrograd sections will be added as the notebook grows.
