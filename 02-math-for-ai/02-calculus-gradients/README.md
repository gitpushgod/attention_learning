# 02.2 Calculus and Gradients

## Purpose

Training is parameter adjustment guided by gradients.

Calculus tells you how a change in one number changes another number. In machine
learning, the most important question is:

```text
If I change this parameter a little, what happens to the loss?
```

If the loss goes up, training should move the parameter the other way. If the
loss goes down, training should keep moving in that direction. Gradients turn
that idea into an algorithm.

## Functions

A function takes an input and produces an output.

```text
input -> function -> output
```

Example:

```text
y = f(x)
f(x) = x^2
```

If `x = 3`:

```text
y = 3^2 = 9
```

If `x = 4`:

```text
y = 4^2 = 16
```

The output changed because the input changed. Calculus studies that kind of
change.

## Derivatives

A derivative measures the local rate of change of a function.

Plain-English meaning:

```text
derivative = how much the output changes when the input changes a tiny amount
```

For:

```text
y = x^2
```

the derivative is:

```text
dy/dx = 2x
```

Read `dy/dx` as:

```text
the change in y with respect to x
```

At `x = 3`:

```text
dy/dx = 2 * 3 = 6
```

Interpretation:

Near `x = 3`, increasing `x` slightly increases `y` about 6 times as much.

For a small change:

```text
change in y ~= derivative * change in x
```

If `x` moves from `3.00` to `3.01`, then:

```text
change in x = 0.01
estimated change in y = 6 * 0.01 = 0.06
```

Actual values:

```text
3.00^2 = 9.0000
3.01^2 = 9.0601
actual change = 0.0601
```

The estimate is close because the change was small.

## Slopes and Signs

The sign of a derivative tells you the direction of change.

If the derivative is positive:

```text
x increases -> y increases
```

If the derivative is negative:

```text
x increases -> y decreases
```

If the derivative is zero:

```text
small changes in x barely change y at that point
```

Example:

```text
y = x^2
dy/dx = 2x
```

At `x = 3`:

```text
dy/dx = 6
```

Increasing `x` increases `y`.

At `x = -3`:

```text
dy/dx = -6
```

Increasing `x` decreases `y`.

At `x = 0`:

```text
dy/dx = 0
```

The function is flat at the bottom.

## Loss Functions

A loss function turns model behavior into one scalar number.

Training tries to make this scalar smaller.

For a single prediction:

```text
loss = (prediction - target)^2
```

This is squared error.

If:

```text
prediction = 5
target = 3
```

then:

```text
loss = (5 - 3)^2
     = 2^2
     = 4
```

If the prediction improves:

```text
prediction = 4
target = 3

loss = (4 - 3)^2
     = 1
```

The loss is lower, so the prediction is better according to this loss function.

## Gradients

A derivative is for one input variable.

A gradient is a collection of derivatives for many variables.

If a loss depends on three parameters:

```text
loss = L(w1, w2, w3)
```

then the gradient is:

```text
gradient = [
  dL/dw1,
  dL/dw2,
  dL/dw3
]
```

Each component answers one question:

```text
If I change this parameter slightly, how does the loss change?
```

Example interpretation:

```text
gradient = [0.5, -2.0, 0.0]
```

Meaning:

- increasing `w1` increases loss, so gradient descent will decrease `w1`
- increasing `w2` decreases loss, so gradient descent will increase `w2`
- changing `w3` locally has little effect

## Gradient Descent

Gradient descent updates parameters in the direction that reduces loss.

Update rule:

```text
parameter = parameter - learning_rate * gradient
```

Why subtract?

The gradient points in the direction of increasing loss. Training wants lower
loss, so it moves in the opposite direction.

Worked example:

```text
parameter = 10
gradient = 3
learning_rate = 0.1
```

Update:

```text
parameter = 10 - 0.1 * 3
          = 10 - 0.3
          = 9.7
```

The positive gradient said "increasing this parameter increases the loss," so
the update decreased the parameter.

Another example:

```text
parameter = 10
gradient = -4
learning_rate = 0.1
```

Update:

```text
parameter = 10 - 0.1 * (-4)
          = 10 + 0.4
          = 10.4
```

The negative gradient said "increasing this parameter decreases the loss," so
the update increased the parameter.

## Learning Rate

The learning rate controls step size.

If it is too small, learning can be extremely slow:

```text
parameter = 10
gradient = 3
learning_rate = 0.0001

new parameter = 10 - 0.0001 * 3
              = 9.9997
```

If it is too large, training can overshoot good values:

```text
parameter = 10
gradient = 3
learning_rate = 10

new parameter = 10 - 10 * 3
              = -20
```

Large steps can bounce across the loss surface instead of settling near a
minimum.

## Chain Rule

Neural networks are composed functions.

A composed function is a function built from other functions.

Example:

```text
z = g(x)
y = f(z)
```

The input `x` affects `z`, and `z` affects `y`.

The full path is:

```text
x -> z -> y
```

The chain rule explains how changes move through that path:

```text
dy/dx = dy/dz * dz/dx
```

Plain-English meaning:

```text
effect of x on y = effect of z on y * effect of x on z
```

This is the core idea behind backpropagation.

### Chain Rule Worked Example

Let:

```text
z = 3x + 2
y = z^2
```

This is a two-step function:

```text
x -> z -> y
```

Step 1:

```text
z = 3x + 2
```

The derivative of `z` with respect to `x` is:

```text
dz/dx = 3
```

Step 2:

```text
y = z^2
```

The derivative of `y` with respect to `z` is:

```text
dy/dz = 2z
```

Chain rule:

```text
dy/dx = dy/dz * dz/dx
      = 2z * 3
      = 6z
```

At `x = 4`:

```text
z = 3*4 + 2 = 14
dy/dx = 6z = 6*14 = 84
```

Interpretation:

Near `x = 4`, increasing `x` by a tiny amount increases `y` about 84 times as
much.

Check with actual values:

```text
x = 4.00
z = 14.00
y = 14.00^2 = 196.0000

x = 4.01
z = 3*4.01 + 2 = 14.03
y = 14.03^2 = 196.8409

change in x = 0.01
change in y = 0.8409
estimated slope = 0.8409 / 0.01 = 84.09
```

The chain rule estimate was 84. The numerical check is close.

## Backpropagation Intuition

Backpropagation is the chain rule applied systematically from the loss backward
through the model.

Forward pass:

```text
input -> layer 1 -> layer 2 -> prediction -> loss
```

Backward pass:

```text
loss -> prediction -> layer 2 -> layer 1 -> parameters
```

Each local derivative says how one step changes the next step. Backpropagation
multiplies these local derivatives along paths through the computation graph.

Tiny example:

```text
x = 2
w = 3
target = 10

prediction = w * x
loss = (prediction - target)^2
```

Forward pass:

```text
prediction = 3 * 2 = 6
loss = (6 - 10)^2 = 16
```

Now compute how `w` affects loss.

The loss depends on prediction:

```text
loss = (prediction - target)^2
d loss / d prediction = 2 * (prediction - target)
```

At `prediction = 6` and `target = 10`:

```text
d loss / d prediction = 2 * (6 - 10)
                       = -8
```

Prediction depends on `w`:

```text
prediction = w * x
d prediction / d w = x
```

At `x = 2`:

```text
d prediction / d w = 2
```

Chain rule:

```text
d loss / d w = d loss / d prediction * d prediction / d w
             = -8 * 2
             = -16
```

Gradient descent update:

```text
w = w - learning_rate * gradient
```

If `learning_rate = 0.1`:

```text
w = 3 - 0.1 * (-16)
  = 3 + 1.6
  = 4.6
```

The weight increased. That makes sense: the prediction was too low (`6` instead
of `10`), and increasing `w` increases the prediction.

## Partial Derivatives

Many model functions depend on multiple inputs.

Example:

```text
y = w*x + b
```

There are two parameters: `w` and `b`.

The partial derivative with respect to `w` asks:

```text
How does y change if w changes while x and b are treated as fixed?
```

Answer:

```text
dy/dw = x
```

The partial derivative with respect to `b` asks:

```text
How does y change if b changes while w and x are treated as fixed?
```

Answer:

```text
dy/db = 1
```

For loss:

```text
prediction = w*x + b
loss = (prediction - target)^2
```

Gradients:

```text
d loss / d w = 2 * (prediction - target) * x
d loss / d b = 2 * (prediction - target)
```

Those two numbers form the gradient for the parameters `[w, b]`.

## Vector Gradients

If:

```text
y = dot(w, x)
```

where:

```text
w = [w1, w2, w3]
x = [x1, x2, x3]
```

then:

```text
y = w1*x1 + w2*x2 + w3*x3
```

The derivative with respect to each weight is the matching input:

```text
dy/dw1 = x1
dy/dw2 = x2
dy/dw3 = x3
```

So:

```text
dy/dw = [x1, x2, x3]
```

This is why inputs appear in weight gradients for linear layers.

## Vanishing and Exploding Gradients

The chain rule multiplies derivatives.

If many derivatives are smaller than 1, their product can shrink:

```text
0.5 * 0.5 * 0.5 * 0.5 = 0.0625
```

This is a vanishing gradient. Earlier layers receive very small updates.

If many derivatives are larger than 1, their product can grow:

```text
3 * 3 * 3 * 3 = 81
```

This is an exploding gradient. Updates can become unstable.

Modern architectures use tools like residual connections, normalization, careful
initialization, and gradient clipping to make gradient flow more stable.

## Autograd

Autograd systems, such as PyTorch autograd, record operations during the forward
pass and apply the chain rule during the backward pass.

You usually do not write derivatives by hand in production training code.

But you still need the mental model because it helps you debug:

- loss not decreasing
- gradients equal to zero
- gradients exploding to very large values
- parameters not receiving gradients
- accidentally detaching tensors from the graph
- wrong reduction causing gradients to be too large or too small

## Common Mistakes

- Thinking the gradient points toward lower loss. It points toward higher loss.
- Forgetting to subtract the gradient during gradient descent.
- Treating a large gradient as automatically good. It may cause instability.
- Treating a zero gradient as automatically good. It may mean learning is stuck.
- Forgetting that the chain rule multiplies local derivatives.
- Ignoring the learning rate when interpreting parameter updates.

## Practice

1. For `y = x^2`, compute `dy/dx` at `x = 3`.
2. For `y = x^2`, compute `dy/dx` at `x = -3`.
3. For `loss = (prediction - target)^2`, compute the derivative with respect to
   `prediction`.
4. If `prediction = 8` and `target = 5`, should gradient descent increase or
   decrease the prediction?
5. If `prediction = 2` and `target = 5`, should gradient descent increase or
   decrease the prediction?
6. Use the chain rule for:

```text
z = 2x - 1
y = z^3
```

Find `dy/dx` at `x = 3`.

7. For:

```text
prediction = w*x
loss = (prediction - target)^2
```

compute `d loss / d w` when:

```text
w = 2
x = 4
target = 10
```

8. Explain why multiplying many derivatives smaller than 1 can make early-layer
   learning slow.

## Project Checkpoint

Build a one-parameter regression example with manual gradients.

Include:

- the model equation
- the loss equation
- a forward pass with actual numbers
- the derivative calculation
- at least five gradient descent updates
- a short explanation of why the parameter moved up or down
