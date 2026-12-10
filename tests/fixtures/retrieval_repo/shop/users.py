"""User accounts."""


def validate_email(address: str) -> bool:
    return "@" in address


def lookupUser(user_id: int) -> dict[str, int]:
    return {"id": user_id}
