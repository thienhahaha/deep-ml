import math
import numpy as np

def chi_square_probability(x, k):
    """
    Calculate the probability density of x in a Chi-square distribution
    with k degrees of freedom.
    """
    # your code here

    if x < 0 or k <= 0:
        return 0.0

    if x == 0 and k < 2:
        return float('inf')

    probability = 1.0
    a = 1 / (2 ** (k / 2) * math.gamma(k / 2))
    b = x ** (k / 2 - 1) * math.exp(-x / 2)
    probability = a * b

    return round(probability, 3)