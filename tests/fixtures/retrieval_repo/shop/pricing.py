"""Discounts on a cart total."""


def apply_discount(total: float, percent: float) -> float:
    return total * (1 - percent / 100)
