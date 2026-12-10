"""Invoices and what is owed on them."""

from dataclasses import dataclass
from datetime import date

from ledger.fees import late_fee_cents


@dataclass
class Invoice:
    number: str
    amount_cents: int
    due: date
    paid_cents: int = 0

    def balance_cents(self) -> int:
        return self.amount_cents - self.paid_cents


def amount_owed_cents(invoice: Invoice, today: date) -> int:
    """Balance plus any late fee. A settled invoice owes nothing."""
    balance = invoice.balance_cents()
    if balance <= 0:
        return 0
    return balance + late_fee_cents(today, invoice.due)
