"""Late fees for unpaid invoices."""

from datetime import date

GRACE_DAYS = 5
DAILY_FEE_CENTS = 25
MAX_FEE_CENTS = 1500


def late_fee_cents(today: date, due: date) -> int:
    """Fee owed on `today` for an invoice that was due on `due`.

    No fee inside the grace period; after it, a daily fee up to a cap.
    """
    days_late = (today - due).days - GRACE_DAYS
    if days_late <= 0:
        return 0
    return min(days_late * DAILY_FEE_CENTS, MAX_FEE_CENTS)
