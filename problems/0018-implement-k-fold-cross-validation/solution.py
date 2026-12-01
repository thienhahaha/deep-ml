import numpy as np
from typing import List, Tuple

def k_fold_cross_validation(n_samples: int, k: int = 5, shuffle: bool = True) -> List[Tuple[List[int], List[int]]]:
    """
    Generate train/test index splits for k-fold cross-validation.
    
    Args:
        n_samples: Total number of samples in the dataset
        k: Number of folds (default 5)
        shuffle: Whether to shuffle indices before splitting (default True)
    
    Returns:
        List of (train_indices, test_indices) tuples
    """
    # Your code here

    arr = np.arange(n_samples)
    arr = np.array(arr)
    if shuffle == True:
        np.random.shuffle(arr)

    result = []
    N = arr.shape[0]
    base = N // k
    extra = N % k
    folds = []
    start = 0

    for i in range(k):
        size = base
        if i < extra:
            size += 1

        folds.append(arr[start: start + size])
        start += size

    for i in range(k):
        test = folds[i]
        train = []

        for j in range(k):
            if j != i:
                train.append(folds[j])

        train = np.concatenate(train)

        result.append((train.tolist(), test.tolist()))

    return result

    pass