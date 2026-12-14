import contextlib

if __name__ == "__main__":
    print("run")


def classify(n):
    """Return a label for n."""
    if n < 0:
        label = "negative"
    elif n == 0:
        label = "zero"
    else:
        label = "positive"
    return label


def first_even(items):
    for item in items:
        if item % 2 == 0:
            return item
    else:
        return None


def read_all(paths):
    out = []
    for p in paths:
        try:
            with open(p) as f, contextlib.suppress(OSError):
                out.append(f.read())
        except ValueError:
            continue
        finally:
            out.append("")
    return out


def countdown(n):
    while n > 0:
        n -= 1
    if n: n = 0
    return n


def outer():
    def inner(xs):
        for x in xs:
            yield x
    try:
        result = list(inner([1]))
    except* TypeError:
        result = []
    return result


def dispatch(cmd):
    match cmd:
        case "go":
            if cmd:
                return 1
    return 0
