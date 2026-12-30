import functools


@functools.lru_cache(maxsize=None)
@register(
    "combine",
)
def combine(
    left: int,
    right: int = 0,
    *,
    scale: float = 1.0,
) -> float:
    """Combine two numbers."""
    total = left + right
    return total * scale
