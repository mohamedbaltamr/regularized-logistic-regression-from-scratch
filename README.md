# Regularized Logistic Regression from Scratch 🧠

A pure Python and NumPy implementation of **Regularized Logistic Regression (L2 / Ridge)** built entirely from scratch. This repository demonstrates the underlying mathematical and programmatic mechanisms of classification models as taught in Andrew Ng's Machine Learning Specialization, without relying on high-level libraries like Scikit-Learn.

## 🚀 Features
- **Pure NumPy Vectorization:** Matrix operations for fast forward passes and gradient calculations.
- **L2 Regularization (Ridge Penalty):** Prevents model overfitting by penalizing large weights ($\lambda$).
- **Early Stopping Mechanism:** Terminates training automatically once the cost function converges.
- **Polished Inference Pipeline:** Predicts the probability and classification of unseen data points.

## 📊 Dataset Context
The model is trained on a synthetic student dataset to predict college admission based on two features:
1. **Extra-curricular Activities Score** (Scale 1-10)
2. **National Exam Score** (Scale 1-100)

## 🧮 Mathematics Implemented

### Cost Function with L2 Regularization:
$$J(\mathbf{w},b) = -\frac{1}{m} \sum_{i=1}^{m} \left[ y^{(i)} \log(f_{\mathbf{w},b}(\mathbf{x}^{(i)})) + (1 - y^{(i)}) \log(1 - f_{\mathbf{w},b}(\mathbf{x}^{(i)})) \right] + \frac{\lambda}{2m} \sum_{j=1}^{n} w_j^2$$

### Gradient Updates:
$$\frac{\partial J}{\partial w_j} = \left( \frac{1}{m} \sum_{i=1}^{m} (f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)})x_j^{(i)} \right) + \frac{\lambda}{m}w_j$$

$$\frac{\partial J}{\partial b} = \frac{1}{m} \sum_{i=1}^{m} (f_{\mathbf{w},b}(\mathbf{x}^{(i)}) - y^{(i)})$$

## 💻 How to Run

1. Clone the repository:
   ```bash
   git clone [https://github.com/YOUR-USERNAME/regularized-logistic-regression-from-scratch.git](https://github.com/YOUR-USERNAME/regularized-logistic-regression-from-scratch.git)
