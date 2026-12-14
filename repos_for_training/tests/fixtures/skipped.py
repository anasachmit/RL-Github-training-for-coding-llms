import abc
from typing import overload


class Shape(abc.ABC):
    @abc.abstractmethod
    def area(self):
        """Return the area."""
        return 0

    def describe(self):
        raise NotImplementedError

    def todo(self):
        ...


@overload
def parse(x: int) -> int: ...
@overload
def parse(x: str) -> str:
    ...
def parse(x):
    """Parse x."""
    pass


def real():
    """The only hole in this file."""
    return 42
