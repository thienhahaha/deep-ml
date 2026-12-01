import numpy as np

def batch_iterator(X, y=None, batch_size=64):
    # Your code here
    # bai nay ko giong k fold, k fold la chia deu 
    # con bai nay la tat caso luong giong nhau
    # tru cai cuoi cungla nho nhat
    X = np.array(X)
    if y is not None:
        y = np.array(y)

    N = X.shape[0]
    base = N // batch_size
    extra = N % batch_size

    result = []
    start = 0
    num_batchs = base + (1 if extra > 0 else 0)

    for i in range(num_batchs):
        size = batch_size
        if i == num_batchs - 1 and extra > 0:
            size = extra 

        if y is not None:
            result.append([X[start: start + size], 
            y[start: start + size]])
        else:
            result.append(X[start: start + size])

        start += size

    return result
    pass