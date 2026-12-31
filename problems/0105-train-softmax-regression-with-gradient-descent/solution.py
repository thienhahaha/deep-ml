import numpy as np


def softmax(Z):
    Z = Z - np.max(Z, axis=0, keepdims=True)
    e = np.exp(Z)

    return e / np.sum(e, axis=0, keepdims=True)


def predict(W, X):
    return softmax(W.T @ X)


def loss_neural(W, X, Y):
    A = predict(W, X)
    A = np.clip(A, 1e-12, 1)
    return -np.sum(np.sum(Y * np.log(A), axis=0))


def softmax_regression(w_init, X, Y, eta, epochs):
    w = w_init.copy()
    N = X.shape[1]
    loss_history = []

    for epoch in range(epochs):
        # tong tuyen tinh
        Z = w.T @ X

        # ham kich hoat
        a = softmax(Z)

        # de bat tinh loss truoc khi cap nhat
        loss_history.append(loss_neural(w, X, Y))

        # toi uu W
        dw = X @ (a - Y).T
        w = w - eta * dw

    return w, loss_history


def train_softmaxreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for Softmax regression, optimizing parameters with Cross Entropy loss.
    """
    # Your code here
    X = X.T
    d, N = X.shape
    X = np.vstack((np.ones((1, N)), X))
    # tu luc nay se la d + 1

    n_classes = int(np.max(y)) + 1
    y_oh = np.zeros((n_classes, y.shape[0]))
    for i in range(N):
        y_oh[int(y[i]), i] = 1

    w_init = np.zeros((d + 1, n_classes))
    eta = learning_rate
    epochs = iterations

    models, loss_histories = softmax_regression(w_init, X, y_oh, eta, epochs)

    return np.round(models.T, 4).tolist(), np.round(loss_histories, 4).tolist()