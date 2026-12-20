import numpy as np

def calculate_eigenvalues(matrix: list[list[float|int]]) -> list[float]:
    matrix = np.array(matrix)
    result = []
    trace = matrix[0, 0] + matrix[1, 1]
    det = (matrix[0, 0] * matrix[1, 1]) - (matrix[0, 1] * matrix[1, 0])

    lamda = np.roots([1, -trace, det])

    return sorted(lamda, reverse=True)