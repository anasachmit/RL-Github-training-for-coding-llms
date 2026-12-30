def pipeline(data):
    """Clean, sort and summarise data."""
    cleaned = [d for d in data if d]
    cleaned.sort()
    total = sum(cleaned)
    count = len(cleaned)
    return total / count


def exactly_three(x):
    a = x + 1
    b = a * 2
    return b


def with_blocks(items):
    out = []
    for item in items:
        out.append(item)
    if not out:
        out = [None]
    out.reverse()
    return out


def same_line(a):
    x = a; y = x; z = y; w = z
    return w


def stubbed(self):
    setup()
    pass
    ...
    raise NotImplementedError


class Report:
    def render(self, rows):
        lines = []
        for row in rows:
            lines.append(str(row))
        @functools.cache
        def footer():
            return "end"
        text = "\n".join(lines)
        return text + footer()
