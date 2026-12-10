import numpy as np

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def predict(Xbar, w):
    return sigmoid(w @ Xbar)

def loss_neural(Xbar, y, w):
    a = predict(Xbar, w)
    a = np.clip(a, 1e-12, 1 - 1e-12)

    return -np.sum(y * np.log(a) + (1 - y) * np.log(1 - a))

def train_logreg(X: np.ndarray, y: np.ndarray, learning_rate: float, iterations: int) -> tuple[list[float], ...]:
    """
    Gradient-descent training algorithm for logistic regression, optimizing parameters with Binary Cross Entropy loss.
    """
    # Your code here

    X = X.T
    Xbar = np.vstack((np.full((1, X.shape[1]), 1), X))
    eta = learning_rate
    epochs = iterations
    d, N = Xbar.shape
    w = np.zeros(d)
    loss_history = []

    for epoch in range(epochs):
        # tong tuyen tinh
        z = w @ Xbar

        # ham kich hoat
        a = sigmoid(z)

        # cho nay la , de bat tinh ham loss truoc khi cap nhat w_init
        loss_history.append(loss_neural(Xbar, y, w))

        # cap nhat w_init
        dw = Xbar @ (a - y)
        w = w - eta * dw

    return np.round(w, 4).tolist(), np.round(loss_history, 4).tolist()

    pass