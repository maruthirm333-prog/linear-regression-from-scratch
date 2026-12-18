# Linear Regression From Scratch

Linear regression built with only NumPy. No scikit-learn and no other machine-learning library. It learns a straight line that predicts an exam score from the hours studied, using gradient descent.

## What the script does

1. Uses a tiny sample dataset of 8 points: hours studied (1 to 8) and exam score (35 to 85)
2. Starts with weight `w = 0` and bias `b = 0`
3. Trains for 1000 epochs with a learning rate of 0.01. Each epoch it predicts, measures the error (mean squared error), computes the gradients and updates `w` and `b`
4. Prints the learned weight, bias and final loss
5. Predicts the score for 6.5 hours of study
6. Plots the data with the learned line, then plots the loss over the epochs

## The maths

```
prediction:  y_pred = w * x + b
loss (MSE):  mean((y - y_pred)^2)
gradients:   dw = (-2/n) * sum(x * (y - y_pred))
             db = (-2/n) * sum(y - y_pred)
update:      w = w - learning_rate * dw
             b = b - learning_rate * db
```

## Output when I ran it

```
Training completed!
Learned weight: 7.3432849216522476
Learned bias: 26.613884300030456
Final loss: 1.1208384057667407
Study hours: 6.5
Predicted score: 74.34523629077006
```

The script uses no random numbers, so it gives the same result every run.

## Run it

```bash
pip install numpy matplotlib
python linear_regression.py
```

Two plot windows open one after the other. Close the first to see the second.
