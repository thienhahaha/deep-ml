import numpy as np

def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:

    matrix = np.array(matrix)
    if mode == "column":
        matrix = matrix.T

    d, N = matrix.shape
    means = np.zeros(d)

    for i in range(d):
        means[i] = np.mean(matrix[i], dtype=float)

    return means.tolist()