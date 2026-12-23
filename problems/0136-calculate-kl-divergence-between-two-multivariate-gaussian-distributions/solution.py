import numpy as np

def multivariate_kl_divergence(mu_p: np.ndarray, Cov_p: np.ndarray, mu_q: np.ndarray, Cov_q: np.ndarray) -> float:
    """
    Computes the KL divergence between two multivariate Gaussian distributions.
    
    Parameters:
    mu_p: mean vector of the first distribution
    Cov_p: covariance matrix of the first distribution
    mu_q: mean vector of the second distribution
    Cov_q: covariance matrix of the second distribution

    Returns:
    KL divergence as a float
    """
    # Your code here
    result = 0.0
    k = mu_p.shape[0]
    
    # (1) ln ... - k
    det_q = np.linalg.det(Cov_q) # tinh det dum khoi tinh lai cho cuc
    det_p = np.linalg.det(Cov_p)
    
    temp1 = np.emath.logn(np.e, det_q / det_p) - k
    # np.emath.logn(x, y) = log_x(y)

    # (2) (u_p - u_q)...
    sigma_q_inv = np.linalg.inv(Cov_q)
    temp2 = (mu_p - mu_q).T @ sigma_q_inv @ (mu_p - mu_q)
    # np.linalg.inv dung tinh ma tran nighc dao , no co gia tri thi ms tinh dc con ko thi bao loi
    # vector hang luc nao vua doi thanh ma tran cung thanh (k, 1) (noi them cai nay bt lau r)

    # (3) tr
    temp3 = np.trace(sigma_q_inv @ Cov_p) 


    result = 0.5 * (temp1 + temp2 + temp3)
    return result

    # de bai : so sanh do lech 2 phan phoi chuan gauss nhieu chieu tu 2 tap khac nhau