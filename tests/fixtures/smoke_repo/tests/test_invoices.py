from datetime import date

from ledger.fees import MAX_FEE_CENTS, late_fee_cents
from ledger.invoices import Invoice, amount_owed_cents

DUE = date(2026, 3, 1)


def test_no_fee_inside_grace_period() -> None:
    assert late_fee_cents(date(2026, 3, 6), DUE) == 0


def test_fee_is_capped() -> None:
    assert late_fee_cents(date(2026, 12, 31), DUE) == MAX_FEE_CENTS


def test_overdue_invoice_owes_balance_plus_fee() -> None:
    invoice = Invoice("INV-1", amount_cents=10_000, due=DUE, paid_cents=4_000)

    assert amount_owed_cents(invoice, date(2026, 3, 10)) == 6_000 + 4 * 25


def test_settled_invoice_owes_nothing() -> None:
    invoice = Invoice("INV-2", amount_cents=5_000, due=DUE, paid_cents=5_000)

    assert amount_owed_cents(invoice, date(2026, 6, 1)) == 0
