def render(name):
    """Return a greeting card."""
    template = """
Dear {name},

    Happy birthday!
"""
    return template.format(name=name)


def banner():
    return """
*****
"""
