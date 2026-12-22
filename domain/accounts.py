"""Match a user's description of an account to their real Questrade accounts.

Nothing here lists known account types: matching works from whatever types and
numbers Questrade returns.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

from pydantic import BaseModel


class Account(BaseModel):
    """The account fields needed to identify an account."""

    number: str
    status: str
    type: str = "Unknown"

    @property
    def is_active(self) -> bool:
        return self.status.casefold() == "active"

    @property
    def label(self) -> str:
        return f"{self.number} ({self.type})"


class AccountChoiceNeeded(Exception):
    """The user has to say which account they mean."""

    def __init__(self, reason: str, choices: Sequence[Account]) -> None:
        self.choices = list(choices)
        options = "\n".join(
            f"{position}. {account.label}"
            for position, account in enumerate(self.choices, start=1)
        )
        super().__init__(f"{reason} Which account should I use?\n{options}")


def _words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.casefold())


def match_accounts(description: str, accounts: Sequence[Account]) -> list[Account]:
    """Return accounts whose number or type appears in the description.

    A type also matches its spelled-out form through the initials, so
    "tax-free savings account" matches TFSA.
    """
    words = _words(description)
    by_number = [account for account in accounts if account.number.casefold() in words]
    if by_number:
        return by_number

    initials = "".join(word[0] for word in words)

    def mentions_type(account: Account) -> bool:
        type_words = _words(account.type)
        if not type_words:
            return False
        return set(type_words) <= set(words) or (
            len(type_words) == 1
            and len(type_words[0]) > 2
            and type_words[0] in initials
        )

    return [account for account in accounts if mentions_type(account)]


def resolve_account(
    description: str | None,
    accounts: Sequence[Account],
    *,
    current: str | None = None,
    offered: Sequence[str] = (),
) -> Account:
    """Pick exactly one active account or raise `AccountChoiceNeeded`.

    `current` is the account number already in use in this conversation, and
    `offered` holds the numbers last shown to the user as a numbered list.
    """
    active = [account for account in accounts if account.is_active]
    if not active:
        raise LookupError("No active Questrade accounts are available.")

    description = (description or "").strip()
    if not description:
        candidates, reason = active, "You have more than one active account."
    else:
        if description.isdecimal() and 1 <= int(description) <= len(offered):
            description = offered[int(description) - 1]
        candidates = match_accounts(description, active)
        reason = f"More than one active account matches '{description}'."
        if not candidates:
            raise AccountChoiceNeeded(
                f"I couldn't find an active account matching '{description}'.",
                active,
            )

    if len(candidates) == 1:
        return candidates[0]
    for account in candidates:
        if account.number == current:
            return account
    raise AccountChoiceNeeded(reason, candidates)
