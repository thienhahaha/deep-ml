def conditional_probability(data, x, y):
    """
    Returns the probability P(Y=y|X=x) from list of (X, Y) pairs.
    Args:
      data: List of (X, Y) tuples
      x: value of X to condition on
      y: value of Y to check
    Returns:
      float: conditional probability, rounded to 4 decimal places
    """
    # Your code here

    cnt_xy = 0
    cnt_x = 0

    for i in range(len(data)):
      a = data[i][0]
      b = data[i][1]

      if a == x and b == y:
        cnt_xy += 1
      
      if a == x:
        cnt_x += 1

    if cnt_x == 0:
      return 0.0
    return round(cnt_xy / cnt_x, 4)

# p(y/x) = p(x && y) / p(x)