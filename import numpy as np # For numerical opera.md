import numpy as np  # For numerical operations and arrays
import pandas as pd  # For loading and handling tabular data
import os  # For file paths (optional but okay to keep)
import matplotlib.pyplot as plt  # For plotting graphs

from sklearn.model_selection import train_test_split  # To split data into train and test sets
from sklearn.metrics import mean_squared_error  # To compute MSE for evaluation
from sklearn.linear_model import LinearRegression  # For comparison with our custom model

# ----------------------------
# 1. Load the dataset
# ----------------------------

path_to_file = "C:/Users/Alvis/Documents/MLProject/multiple_linear_regression_dataset.csv"  # Path to your CSV file
df = pd.read_csv(path_to_file)  # Read CSV file into a DataFrame

print(df.head())  # Show first few rows to verify data
print(df.shape)  # Show number of rows and columns

# ----------------------------
# 2. Separate features (X) and target (y)
# ----------------------------

target_col = "income"  # We tell Python that "income" is the target variable we want to predict.

X = df[["age", "experience"]].values  # Select only the two input features: age and experience. Convert to NumPy array.
y = df[[target_col]].values  # Select the income column as the target. Also convert to NumPy array.

print("X shape:", X.shape)  # Shows number of rows and how many features.
print("y shape:", y.shape)  # Shows number of rows and that y is one column only.

# ----------------------------
# 3. Train–test split
# ----------------------------

# Import already done above, but leaving comment for clarity.
# from sklearn.model_selection import train_test_split  # Import function that splits data properly.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)  # Split data: 80% training, 20% testing. random_state=42 ensures the same split every time.

print("Train size:", X_train.shape[0])  # Shows number of training samples.
print("Test size:", X_test.shape[0])  # Shows number of testing samples.

# ----------------------------
# 4. Feature scaling (standardization)
# ----------------------------

X_mean = X_train.mean(axis=0)  # Compute mean of each column (age and experience) using training data only.
X_std = X_train.std(axis=0)  # Compute standard deviation of each column, again from training data only.

print("Means:", X_mean)  # Show the means for understanding.
print("Stds:", X_std)  # Show the standard deviations.

X_train_scaled = (X_train - X_mean) / X_std  # Standardize training set: subtract mean and divide by std.
X_test_scaled = (X_test - X_mean) / X_std  # Standardize test set using training mean and training std (IMPORTANT).

print("Scaled train mean (approx):", X_train_scaled.mean(axis=0))  # Should be near 0.
print("Scaled train std (approx):", X_train_scaled.std(axis=0))  # Should be near 1.

# ----------------------------
# 5. Add bias column (x0 = 1)
# ----------------------------

m_train = X_train_scaled.shape[0]  # Number of training samples.
m_test = X_test_scaled.shape[0]  # Number of test samples.

X_train_bias = np.hstack([np.ones((m_train, 1)), X_train_scaled])  # Add a column of ones at the start → this becomes θ0 (bias term).
X_test_bias = np.hstack([np.ones((m_test, 1)), X_test_scaled])  # Add same bias column for test set.

print("X_train_bias shape:", X_train_bias.shape)  # Now each row has 3 columns: [1, age_scaled, exp_scaled].
print("X_test_bias shape:", X_test_bias.shape)

# ----------------------------
# 6. Hypothesis (prediction) function
# ----------------------------

def predict_linear(X, theta):
    return X.dot(theta)  # This computes hθ(x) = Xθ. It multiplies all features with their θ values to produce predicted income.

# ----------------------------
# 7. Cost function with regularization
# ----------------------------

def compute_cost(X, y, theta, lam):
    m = X.shape[0]  # Number of training samples.
    y_pred = predict_linear(X, theta)  # Predicted income values.
    errors = y_pred - y  # Difference between predictions and actual income.
    mse_term = (1 / (2 * m)) * np.sum(errors ** 2)  # Mean squared error part of cost.
    theta_reg = theta.copy()  # Copy theta so we can modify it for regularization.
    theta_reg[0, 0] = 0  # Make θ0 = 0 so it is NOT regularized.
    reg_term = (lam / (2 * m)) * np.sum(theta_reg ** 2)  # Regularization penalty (L2).
    return mse_term + reg_term  # Final cost = MSE + regularization

# ----------------------------
# 8. Gradient descent with regularization
# ----------------------------

def gradient_descent(X, y, alpha=0.01, lam=0.1, n_iters=1000):
    m, n_plus1 = X.shape  # m = samples, n+1 = number of θs including bias.
    theta = np.zeros((n_plus1, 1))  # Start θ from all zeros.
    cost_history = []  # A list to save cost at each step.
    for i in range(n_iters):  # Loop over the number of iterations.
        y_pred = predict_linear(X, theta)  # Compute predictions.
        errors = y_pred - y  # Compute errors.
        grad = (1 / m) * X.T.dot(errors)  # Gradient of MSE part.
        theta_reg = theta.copy()  # Copy θ for regularization term.
        theta_reg[0, 0] = 0  # Remove θ0 from regularization.
        grad += (lam / m) * theta_reg  # Add regularization gradient.
        theta = theta - alpha * grad  # Update θ using gradient descent formula.
        cost = compute_cost(X, y, theta, lam)  # Compute updated cost.
        cost_history.append(cost)  # Save cost for plotting.
        if (i + 1) % 100 == 0:  # Print every 100 iterations.
            print("Iteration", i + 1, "Cost:", round(cost, 4))  # Show progress every 100 steps.
    return theta, cost_history  # Return final θ and list of all costs.

# ----------------------------
# 9. Run gradient descent
# ----------------------------

alpha = 0.01  # Learning rate: how big each update step is.
lam = 0.1  # Regularization strength. You can change it later.
n_iters = 2000  # Number of gradient descent iterations.

theta_final, cost_history = gradient_descent(
    X_train_bias, y_train, alpha=alpha, lam=lam, n_iters=n_iters
)  # This runs the training and gives final θ values and all past costs.

print("Final theta:", theta_final.reshape(-1))  # Shows the learned parameters.

# ----------------------------
# 10. Plot convergence curve (Cost vs Iterations)
# ----------------------------

plt.figure()  # Create a new empty plot.
plt.plot(range(len(cost_history)), cost_history)  # x-axis = iteration number, y-axis = cost value.
plt.xlabel("Iteration")  # Label for x-axis.
plt.ylabel("Cost J(theta)")  # Label for y-axis.
plt.title("Convergence of Gradient Descent")  # Title of the plot.
plt.grid(True)  # Add grid to make it easier to see.
plt.show()  # Display the plot.
# This plot should smoothly go downward. If it increases or oscillates, reduce alpha.

# ----------------------------
# 11. Evaluate our custom model on the test set
# ----------------------------

y_test_pred_custom = predict_linear(X_test_bias, theta_final)  # Predict income values using our trained θ.

mse_custom = mean_squared_error(y_test, y_test_pred_custom)  # Compare with actual incomes using MSE.
print("MSE (Custom Model):", mse_custom)  # Print the error.

# ----------------------------
# 12. Compare with scikit-learn LinearRegression
# ----------------------------

lin_reg = LinearRegression()  # Create model object.
lin_reg.fit(X_train_scaled, y_train)  # Train model using scaled features (no bias column).

y_test_pred_sklearn = lin_reg.predict(X_test_scaled)  # Predict on test set.
mse_sklearn = mean_squared_error(y_test, y_test_pred_sklearn)  # Compute MSE for sklearn model.

print("MSE (sklearn LinearRegression):", mse_sklearn)  # Show comparison result.
print("Intercept (sklearn):", lin_reg.intercept_)  # Shows θ0 from sklearn.
print("Coefficients (sklearn):", lin_reg.coef_)  # Shows θ1 and θ2 for age and experience.
