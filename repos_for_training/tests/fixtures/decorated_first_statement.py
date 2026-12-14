import functools


def make_logger(fn):
    """Wrap fn so that every call is printed."""
    @functools.wraps(fn)
    def wrapper(*args):
        print(fn.__name__, args)
        return fn(*args)
    return wrapper
