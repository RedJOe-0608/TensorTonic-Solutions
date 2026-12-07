import numpy as np

def activation_functions(x: float, activation: str) -> list:
    """
    Returns the activation value and analytical derivative.
    """
    match activation:
        case "relu":
            return relu_activation(x), relu_derivative(x)
        case "leaky_relu":
            return leaky_relu_activation(x), leaky_relu_derivative(x)
        case "sigmoid":
            return sigmoid_activation(x), sigmoid_derivative(x)
        case "tanh":
            return tanh_activation(x), tanh_derivative(x)
        case "gelu":
            return gelu_activation(x), gelu_derivative(x)
        case "swish":
            return swish_activation(x), swish_derivative(x)
        case _:
            raise ValueError("Unsupported activation function")


def relu_activation(x):
    return np.maximum(x, 0)

def relu_derivative(x):
    return np.where(x > 0, 1, 0)

def leaky_relu_activation(x, alpha=0.01):
    return np.where(x > 0, x, alpha * x)

def leaky_relu_derivative(x, alpha=0.01):
    return np.where(x > 0, 1, alpha)

def sigmoid_activation(x):
    return 1 / (1 + np.exp(-x))

def sigmoid_derivative(x):
    activation = sigmoid_activation(x)
    return activation * (1 - activation)

def tanh_activation(x):
    return (np.exp(x) - np.exp(-x)) / (np.exp(x) + np.exp(-x))

def tanh_derivative(x):
    activation = tanh_activation(x)
    return 1 - activation **2

def gelu_activation(x):
    u = np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)
    return 0.5 * x * (1 + np.tanh(u))

def gelu_derivative(x):
    u = np.sqrt(2 / np.pi) * (x + 0.044715 * x**3)
    t = np.tanh(u)

    du = np.sqrt(2 / np.pi) * (1 + 3 * 0.044715 * x**2)

    return 0.5 * (1 + t) + 0.5 * x * (1 - t**2) * du

def swish_activation(x):
    return x * sigmoid_activation(x)

def swish_derivative(x):
    s = sigmoid_activation(x)
    return s + x * s * (1 - s)