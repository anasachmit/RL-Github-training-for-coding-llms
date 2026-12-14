class Outer:
    """Outer class."""

    class Inner:
        def value(self):
            return 1

    def method(self):
        def helper(x):
            return x + 1

        class Local:
            def ignored(self):
                return 2

        return helper(Local().ignored())


def factory():
    class Made:
        def m(self):
            return 3
    return Made
