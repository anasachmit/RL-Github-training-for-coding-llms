class Counter:
    """Count things."""

    def __init__(self):
        self.n = 0

    def add(self, k=1):
        """Add k."""
        self.n += k
        return self.n
