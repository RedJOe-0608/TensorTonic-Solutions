import numpy as np

def perceptron(X: list, y: list, lr: float = 0.1, epochs: int = 100) -> tuple:
    """
    Returns the trained weight list and bias.
    """

    X = np.array(X, dtype=np.float64)
    y = np.array(y)

    num_samples, num_features = X.shape
    weights = np.zeros(num_features, dtype=np.float64)
    bias = 0.0

    for epoch in range(epochs):
        for j in range(num_samples):
            z = np.dot(weights, X[j]) + bias
            y_pred = np.where(z >= 0, 1, 0)

            error = (y[j] - y_pred)

            #updates
            weights += lr * error * X[j]
            bias += lr * error

    return weights, bias