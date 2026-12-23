import numpy as np

def simulate_markov_chain(transition_matrix, initial_state, num_steps):
    # Your code here
    N, d = transition_matrix.shape
    result = np.zeros(num_steps + 1, dtype = int)
    result[0] = initial_state

    for i in range(1, num_steps + 1, 1):
        last_state = result[i - 1]
        result[i] = np.random.choice(N, p=transition_matrix[last_state])

    return result
    # bai xam l ko can quan tam