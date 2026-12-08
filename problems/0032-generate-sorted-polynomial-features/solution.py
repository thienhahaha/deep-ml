import numpy as np
from itertools import combinations_with_replacement

def recursion(x_i, deg, d, deg_cur, num_cur, d_cur, temp):
    if deg_cur == 0:
        temp.append(num_cur)
        return

    for i in range(d_cur, d, 1):
        recursion(x_i, deg, d, deg_cur - 1, num_cur * x_i[i], i, temp)

def polynomial_features(X, degree):
    # ✏️  Your code here
    Xbar = X.T
    result = []

    d, N = Xbar.shape
    for i in range(N):
        temp = []
        x_i = Xbar[:, i]

        for deg in range(degree + 1):
            recursion(x_i, deg, d, deg, 1.0, 0, temp)

        temp.sort()
        result.append(temp)

    return np.array(result)

    pass