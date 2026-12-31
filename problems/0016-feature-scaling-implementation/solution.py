import numpy as np

def feature_scaling(data: np.ndarray) -> (np.ndarray, np.ndarray):
    # Your code here

    data = data.T
    d, N = data.shape

    mu = np.mean(data, axis=1, keepdims=True)
    o = np.std(data, axis=1, keepdims=True)

    # chuan hoa chuan gauss
    standardized_data = np.zeros((d, N))
    for i in range(N):
        standardized_data[:, i] = (data[:, i] - mu[:, 0]) / o[:, 0]

    # chuan hoa minmax
    data_min = np.min(data, axis=1, keepdims=True)
    data_max = np.max(data, axis=1, keepdims=True)
    normalized_data = (data - data_min) / (data_max - data_min)

    return np.round(standardized_data.T, 4), np.round(normalized_data.T, 4)