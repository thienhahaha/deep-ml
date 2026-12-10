import numpy as np

def GD(Xbar, y, w_init, eta, epochs):
    N = Xbar.shape[1]
    w = w_init.copy()

    for epoch in range(epochs):
        # tong tuyen tinh
        z = w @ Xbar

        # cap nhat w 
        dw = (2 / N) * Xbar @ (z - y)
        w = w - eta * dw

    return w

def SGD(Xbar, y, w_init, eta, epochs):
    N = Xbar.shape[1]
    w = w_init.copy()

    for epoch in range(epochs):
        for i in range(N):
            x_i = Xbar[:, i]
            y_i = y[i]

            # tong tuyen tinh
            z = w @ x_i

            # cap nhat w 
            dw = 2 * (z - y_i) * x_i
            w = w - eta * dw

    return w

def mini_batch(Xbar, y, w_init, eta, epochs, batch_size):
    N = Xbar.shape[1]
    w = w_init.copy()

    for epoch in range(epochs):
        for start in range(0, N, batch_size):
            end = start + batch_size
            x_b = Xbar[:, start:end]
            y_b = y[start:end]

            # tong tuyen tinh
            z = w @ x_b

            # cap nhat w 
            dw = (2 / len(y_b)) * x_b @ (z - y_b)
            w = w - eta * dw

    return w


def gradient_descent(X, y, weights, learning_rate, n_epochs, batch_size=1, method='batch'):
    """
    Perform gradient descent optimization.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights
    """
    # Your code here

    Xbar = X.T

    if method == 'batch':
        return GD(Xbar, y, weights, learning_rate, n_epochs)
    elif method == 'stochastic':
        return SGD(Xbar, y, weights, learning_rate, n_epochs)
    elif method == 'mini_batch':
        return mini_batch(Xbar, y, weights, learning_rate, n_epochs, batch_size)
    else:
        raise ValueError("method không hợp lệ")

    pass
