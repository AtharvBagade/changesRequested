"""Track stock levels for a small shop."""

from dataclasses import dataclass


@dataclass
class Item:
    sku: str
    quantity: int
    reorder_at: int = 5


class Inventory:
    def __init__(self) -> None:
        self.items: dict[str, Item] = {}

    def add(self, sku: str, quantity: int) -> None:
        item = self.items.get(sku)
        if item is None:
            self.items[sku] = Item(sku, quantity)
        else:
            item.quantity += quantity

    def remove(self, sku: str, quantity: int) -> None:
        item = self.items[sku]
        if item.quantity < quantity:
            raise ValueError(f"only {item.quantity} of {sku} left")
        item.quantity -= quantity

    def needs_reorder(self) -> list[str]:
        return [
            item.sku
            for item in self.items.values()
            if item.quantity <= item.reorder_at
        ]
