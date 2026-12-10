"""Price lookups and discounts."""

PRICES = {"apple": 30, "pear": 45}


def unit_price(sku: str) -> int:
    return PRICES[sku]


def total(sku: str, quantity: int, discount: float = 0.0) -> int:
    gross = unit_price(sku) * quantity
    return round(gross * (1 - discount))
