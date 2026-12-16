import numpy as np
from scipy.optimize import linprog


def perceptron(w_init, Xbar, y, eta=0.001, max_epoch=10000):
    w = w_init.copy()
    N = Xbar.shape[1]

    for epoch in range(max_epoch):
        n_errors = 0

        for i in np.random.permutation(N):
            x_i = Xbar[:, i]

            # tong tuyen tinh
            z = np.dot(w, x_i)      

            # ham kich hoat (sgn), toi uu w neu diem dang xet bi sai thoi (qua hoi quy logistic voi hoi quy softmax 
            # moi la cap nhat lien tuc du diem dang xet la dung)
            o = y[i] * z

            if o <= 0:# neu phan loai loi
                dw = y[i] * x_i
                w = w + eta * dw
                n_errors += 1

        if n_errors == 0: 
            return w

    return w


def giai_he(M, r):
    Mr = np.column_stack([M, r])
    rank_M = np.linalg.matrix_rank(M)
    rank_Mr = np.linalg.matrix_rank(Mr)
    so_an = M.shape[1]

    if rank_M < rank_Mr:
        return 0, None

    x0 = np.linalg.lstsq(M, r, rcond=None)[0] # nghiem rieng
    if rank_M == so_an:
        return 1, x0

    return 2, x0


def linearly_separable(X, y):
    """Return (separable, w, b): whether one threshold unit can split the labels, with a witness."""
    X = np.asarray(X, dtype=float)            
    y = np.asarray(y)                      

    Xbar = X.T
    d, N = Xbar.shape
    A = np.zeros((d, 0))
    B = np.zeros((d, 0))
    
    for i in range(N):
        if y[i] == 1:
            A = np.hstack([A, Xbar[:, [i]]])
        else:
            B = np.hstack([B, Xbar[:, [i]]])

    m, k = A.shape[1], B.shape[1]
    if m == 0:
        return True, np.zeros(d), -1.0
    if k == 0:
        return True, np.zeros(d), 1.0

    # gia su ton tai diem z thuoc ca 2 bao loi cua A va B
    M = np.zeros((d + 2, m + k))
    M[:d, :m] = A
    M[:d, m:] = -B
    M[d, :m] = 1
    M[d + 1, m:] = 1

    r = np.zeros(d + 2)
    r[d] = 1
    r[d + 1] = 1

    loai, x0 = giai_he(M, r)

    if loai == 0: # vo nghiem
        giao_nhau = False
    elif loai == 1: # nghiem duy nhat
        giao_nhau = bool(np.all(x0 >= -1e-9))
    else: # vo so no
        if np.all(x0 >= -1e-9): # nghiem rieng ms tim ko am
            giao_nhau = True
        else: # ep tim nghiem ko am
            res = linprog(np.zeros(m + k), A_eq=M, b_eq=r,
                          bounds=(0, None), method="highs")
            giao_nhau = (res.status == 0)

    if giao_nhau:
        return False, None, None

    # toi day la TH ton tai w, h lam perceptron
    s = np.where(y == 1, 1.0, -1.0) 
    w_init = np.zeros(d + 1)
    Xbar_b = np.vstack([Xbar, np.ones((1, N))])


    W = perceptron(w_init, Xbar_b, s)

    return True, W[:d], float(W[d])

    pass
