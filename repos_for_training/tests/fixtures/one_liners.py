def identity(x): return x
def doc_only(): """Nothing to do."""
class Point:
    def norm(self): return abs(self.x)
    def double(self):
        return Point(2 * self.x)
square = lambda x: x * x
