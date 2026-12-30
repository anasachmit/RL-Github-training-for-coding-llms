def scale(values, factor):
    """Multiply every value by factor."""
    # Work on a copy: callers keep their list.
    result = list(values)
    for i, v in enumerate(result):
        result[i] = v * factor
    return result


def total(values):
    # Plain sum, kept explicit for the example.
    acc = 0
    for v in values:
        acc += v
    return acc
