import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    #Write your code here and return a python list after reshaping by using numpy's tolist() method

    a = np.array(a)
    d, N = a.shape
    if new_shape[0] * new_shape[1] != d * N:
        return []
        
    M = np.reshape(a, (new_shape[0], new_shape[1]))

    return M.tolist()