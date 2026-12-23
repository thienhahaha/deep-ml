import math

def binomial_probability(n: int, k: int, p: float) -> float:
    """
    Calculate the probability of exactly k successes in n Bernoulli trials.
    
    Args:
        n: Total number of trials
        k: Number of successes
        p: Probability of success on each trial
    
    Returns:
        Probability of k successes
    """
    # Your code here

    result = 1.0
    for i in range(0, n, 1):
        result = math.comb(n, k) * (p ** k) * ((1 - p) ** (n - k))
    # comb la ham C (k, n) trong math

    return result

    pass