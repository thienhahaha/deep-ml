import numpy as np

def min_max(x: list[float]) -> list[float]:
    """
    Perform Min-Max normalization to scale values to [0, 1].
    
    Args:
        x: A list of numerical values
    
    Returns:
        A new list with values normalized to [0, 1]
    """
    # Your code here
    x = np.array(x)
    N = x.shape[0]
    result = np.zeros(N)

    numMin = np.min(x)
    numMax = np.max(x)
    if numMax == numMin:
        return result.tolist()

    for i in range(N):
        result[i] = (x[i] - numMin) / (numMax - numMin)

    return result.tolist()