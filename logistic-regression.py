import numpy as np

# 1. Prepare training data (5 students)
# Feature 1: Extra-curricular activities | Feature 2: National exam score
X = np.array([
    [9, 85],  # Student 1 (Admitted)
    [2, 45],  # Student 2 (Rejected)
    [3, 90],  # Student 3 (Admitted)
    [8, 50],  # Student 4 (Rejected)
    [6, 70]   # Student 5 (Admitted)
])

y = np.array([1, 0, 1, 0, 1])  # True labels (1: Admitted, 0: Rejected)

# 2. Hyperparameters and Weights Initialization
w = np.zeros(X.shape[1])       # Initialize weights with zeros
b = 0                          # Initialize bias with zero
m = len(y)                     # Number of training examples
learning_rate = 0.001          # Gradient descent learning rate (Alpha)
repetitions = 1000000          # Maximum number of iterations
lambda_reg = 1                 # L2 Regularization parameter (Lambda)
previous_cost = float('inf')   # Used for early stopping check

print("=" * 50)
print("🚀 Training Regularized Logistic Regression Model from Scratch...")
print("=" * 50)

# 3. Training Loop (Gradient Descent)
for i in range(repetitions):

    # Compute linear combination (Z = X.w + b)
    z = np.dot(X, w) + b

    # Compute Sigmoid activation function (Predictions)
    f_wb = 1 / (1 + np.e**(-z))

    # Calculate prediction error
    error = f_wb - y

    # Calculate Cross-Entropy Cost with L2 Regularization Penalty
    cross_entropy_cost = (-1 / m) * np.sum((y * np.log(f_wb)) + ((1 - y) * np.log(1 - f_wb)))
    l2_penalty = (lambda_reg / (2 * m)) * np.sum(w**2)
    current_cost = cross_entropy_cost + l2_penalty

    # Calculate Gradients (with L2 Regularization derivative for weights)
    dj_dw = ((1 / m) * np.dot(X.T, error)) + ((lambda_reg / m) * w)
    dj_db = (1 / m) * np.sum(error)

    # Update parameters
    w = w - (learning_rate * dj_dw)
    b = b - (learning_rate * dj_db)

    # Print cost every 50,000 iterations to monitor progress
    if i % 50000 == 0:
        print(f"Iteration {i:6d} | Current Cost: {current_cost:.6f}")

    # Early stopping if the cost stops decreasing (Convergence)
    if (previous_cost - current_cost) < 0.0000001:
        print("-" * 50)
        print("🎯 Model Converged Successfully!")
        print(f"Final Weights (w): {w}")
        print(f"Final Bias (b)   : {b}")
        print("-" * 50)
        break
        
    previous_cost = current_cost

# 4. Inference / Prediction on a New Student
print("\n🔮 Predicting for a New Student...")
new_student = np.array([4, 65])  # 4 activities, 65 exam score

# Forward pass for the new sample
z_new = np.dot(new_student, w) + b
prediction_probability = 1 / (1 + np.e**(-z_new))

print(f"Admission Probability: {prediction_probability * 100:.2f}%")

# Classification decision based on 0.5 threshold
if prediction_probability >= 0.5:
    print("Decision: 🎉 This student is ACCEPTED!")
else:
    print("Decision: ❌ This student is REJECTED.")
print("=" * 50)