import numpy as np
import matplotlib.pyplot as plt


# =========================================================
# 1. DATASET
# =========================================================

X = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=float)
y = np.array([35, 40, 50, 55, 65, 70, 78, 85], dtype=float)


# =========================================================
# 2. MODEL PARAMETERS
# =========================================================

w = 0.0
b = 0.0


# =========================================================
# 3. HYPERPARAMETERS
# =========================================================

learning_rate = 0.01
epochs = 1000


# =========================================================
# 4. TRAINING
# =========================================================

n = len(X)

loss_history = []

for epoch in range(epochs):

    # Prediction
    y_pred = w * X + b

    # Calculate loss (Mean Squared Error)
    loss = np.mean((y - y_pred) ** 2)

    # Store loss
    loss_history.append(loss)

    # Calculate gradients
    dw = (-2 / n) * np.sum(X * (y - y_pred))
    db = (-2 / n) * np.sum(y - y_pred)

    # Update parameters
    w = w - learning_rate * dw
    b = b - learning_rate * db


# =========================================================
# 5. TRAINED MODEL
# =========================================================

print("Training completed!")

print("Learned weight:", w)
print("Learned bias:", b)

print("Final loss:", loss_history[-1])


# =========================================================
# 6. MAKE A NEW PREDICTION
# =========================================================

hours = 6.5

prediction = w * hours + b

print("Study hours:", hours)
print("Predicted score:", prediction)


# =========================================================
# 7. VISUALIZE THE MODEL
# =========================================================

plt.scatter(X, y, label="Actual data")

plt.plot(X, w * X + b, label="Learned line")

plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")

plt.title("Linear Regression From Scratch")

plt.legend()

plt.show()


# =========================================================
# 8. VISUALIZE LOSS
# =========================================================

plt.plot(loss_history)

plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.title("Training Loss")

plt.show()