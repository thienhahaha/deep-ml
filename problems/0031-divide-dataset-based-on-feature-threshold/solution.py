import numpy as np

def divide_on_feature(X, feature_i, threshold):
    # Your code here
    X = np.array(X)
    N, d = X.shape
    X_1 = np.empty((0, d), dtype = X.dtype)
    X_2 = np.empty((0, d), dtype = X.dtype)

    for i in range(N):
        if X[i, feature_i] >= threshold:
            X_1 = np.vstack([X_1, X[i]])
        else:
            X_2 = np.vstack([X_2, X[i]])

    return [X_1, X_2]
    pass