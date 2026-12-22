"""One-time order approvals, preview limits, and duplicate-submission protection.

Approvals live in memory and expire quickly. The status of each approval is also
stored in SQLite, so an order that may have reached Questrade is never sent twice,
even after a restart.

Status values: pending -> executing -> completed | unknown, or pending -> cancelled.
"""

from __future__ import annotations

import hashlib
import json
import secrets
import sqlite3
import threading
import time
from collections import defaultdict, deque
from collections.abc import Iterator
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path

from config import settings
from domain.orders import EquityOrderRequest

APPROVAL_TTL_SECONDS = settings.orders.approval_seconds
RATE_WINDOW_SECONDS = 60
MAX_PREVIEWS_PER_WINDOW = settings.orders.max_previews_per_minute
DUPLICATE_WINDOW_SECONDS = settings.orders.duplicate_window_seconds
RECORD_TTL_SECONDS = 24 * 60 * 60 + APPROVAL_TTL_SECONDS

_CREATE_TABLE = """
CREATE TABLE IF NOT EXISTS order_idempotency (
    key_hash TEXT PRIMARY KEY,
    token_hash TEXT NOT NULL,
    status TEXT NOT NULL,
    approval_expires_at REAL NOT NULL,
    expires_at REAL NOT NULL,
    result_json TEXT
)
"""


@dataclass(frozen=True)
class Approval:
    """A previewed order waiting for the user's decision."""

    token: str
    idempotency_key: str
    order: EquityOrderRequest
    expires_at: float


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _fingerprint(order: EquityOrderRequest) -> str:
    return _hash(json.dumps(order.model_dump(mode="json"), sort_keys=True))


class OrderApprovals:
    """Issue approvals and allow each one to be executed at most once."""

    def __init__(self, database: Path) -> None:
        self._database = database
        self._database_ready = False
        self._lock = threading.RLock()
        self._approvals: dict[str, Approval] = {}
        self._preview_times: dict[str, deque[float]] = defaultdict(deque)
        self._blocked_until: dict[str, float] = {}

    @contextmanager
    def reserve(self, order: EquityOrderRequest) -> Iterator[None]:
        """Apply rate and duplicate limits while an order preview is built.

        If the preview fails, the same order can be previewed again right away.
        """
        now = time.monotonic()
        fingerprint = _fingerprint(order)
        with self._lock:
            self._drop_expired()
            previews = self._preview_times[order.account_number]
            while previews and now - previews[0] >= RATE_WINDOW_SECONDS:
                previews.popleft()
            if len(previews) >= MAX_PREVIEWS_PER_WINDOW:
                raise RuntimeError("Order preview rate limit reached; wait one minute.")
            if fingerprint in self._blocked_until:
                raise RuntimeError(
                    "A matching order was previewed or submitted recently. "
                    "Wait before retrying."
                )
            previews.append(now)
            self._blocked_until[fingerprint] = now + APPROVAL_TTL_SECONDS
        try:
            yield
        except BaseException:
            with self._lock:
                self._blocked_until.pop(fingerprint, None)
            raise

    def issue(self, order: EquityOrderRequest) -> Approval:
        """Create a short-lived approval for a reserved order."""
        approval = Approval(
            token=secrets.token_urlsafe(24),
            idempotency_key=secrets.token_urlsafe(24),
            order=order,
            expires_at=time.monotonic() + APPROVAL_TTL_SECONDS,
        )
        now = time.time()
        with self._lock:
            with self._connect("Could not persist the order approval safely.") as db:
                db.execute("DELETE FROM order_idempotency WHERE expires_at <= ?", (now,))
                db.execute(
                    "INSERT INTO order_idempotency (key_hash, token_hash, status, "
                    "approval_expires_at, expires_at) VALUES (?, ?, 'pending', ?, ?)",
                    (
                        _hash(approval.idempotency_key),
                        _hash(approval.token),
                        now + APPROVAL_TTL_SECONDS,
                        now + RECORD_TTL_SECONDS,
                    ),
                )
            self._approvals[approval.token] = approval
            self._blocked_until[_fingerprint(order)] = approval.expires_at
        return approval

    def claim(
        self, token: str, idempotency_key: str
    ) -> tuple[EquityOrderRequest | None, dict[str, object] | None]:
        """Use up an approval just before its order is submitted.

        Returns `(order, None)` when the order should be submitted now, or
        `(None, result)` when it already completed and must not be sent again.
        """
        with self._lock:
            self._drop_expired()
            record = self._load(idempotency_key)
            if record is None:
                raise LookupError("The idempotency key is unknown or expired.")
            if record["token_hash"] != _hash(token):
                raise ValueError("The confirmation token does not match this preview.")
            if record["approval_expires_at"] <= time.time():
                raise RuntimeError(
                    "The order approval has expired. Preview the order again."
                )
            if record["status"] == "completed":
                return None, json.loads(record["result_json"])
            if record["status"] != "pending":
                raise RuntimeError(
                    "This idempotency key cannot be retried safely. "
                    "Check the Questrade account for the order."
                )
            approval = self._approvals.get(token)
            if approval is None:
                raise LookupError(
                    "The order approval is missing or expired. "
                    "Preview the order again."
                )
            # Recorded before submission so a crash can never lead to a resend.
            self._set_status(
                idempotency_key,
                "executing",
                failure="Could not safely record order execution state.",
            )
            del self._approvals[token]
            self._blocked_until[_fingerprint(approval.order)] = (
                time.monotonic() + DUPLICATE_WINDOW_SECONDS
            )
            return approval.order, None

    def mark_completed(self, idempotency_key: str, result: dict[str, object]) -> None:
        """Save the response of a successful submission."""
        self._set_status(
            idempotency_key,
            "completed",
            result=result,
            failure=(
                "Questrade returned an order, but its result could not be saved. "
                "Check Questrade before retrying."
            ),
        )

    def mark_unknown(self, idempotency_key: str) -> None:
        """Block retries of a submission that may have reached Questrade."""
        self._set_status(
            idempotency_key,
            "unknown",
            failure=(
                "Order submission failed and its outcome could not be recorded. "
                "Check Questrade before placing another order."
            ),
        )

    def cancel(self, token: str) -> None:
        """Discard an approval; cancelling an unknown token does nothing."""
        with self._lock:
            approval = self._approvals.pop(token, None)
            if approval is None:
                return
            self._blocked_until.pop(_fingerprint(approval.order), None)
            self._set_status(
                approval.idempotency_key,
                "cancelled",
                failure="Could not persist cancellation of the preview.",
            )

    def _drop_expired(self) -> None:
        now = time.monotonic()
        self._approvals = {
            token: approval
            for token, approval in self._approvals.items()
            if approval.expires_at > now
        }
        self._blocked_until = {
            fingerprint: until
            for fingerprint, until in self._blocked_until.items()
            if until > now
        }

    @contextmanager
    def _connect(self, failure: str) -> Iterator[sqlite3.Connection]:
        """Open a transaction, reporting database problems as `failure`."""
        try:
            with closing(sqlite3.connect(self._database, timeout=10)) as db, db:
                db.row_factory = sqlite3.Row
                if not self._database_ready:
                    db.execute(_CREATE_TABLE)
                    # Left over from a process that stopped during a submission.
                    db.execute(
                        "UPDATE order_idempotency SET status = 'unknown' "
                        "WHERE status = 'executing'"
                    )
                yield db
            self._database_ready = True
        except sqlite3.Error as error:
            raise RuntimeError(failure) from error

    def _load(self, idempotency_key: str) -> sqlite3.Row | None:
        with self._connect("Could not verify order idempotency state.") as db:
            return db.execute(
                "SELECT * FROM order_idempotency WHERE key_hash = ? AND expires_at > ?",
                (_hash(idempotency_key), time.time()),
            ).fetchone()

    def _set_status(
        self,
        idempotency_key: str,
        status: str,
        *,
        failure: str,
        result: dict[str, object] | None = None,
    ) -> None:
        with self._lock, self._connect(failure) as db:
            db.execute(
                "UPDATE order_idempotency SET status = ?, result_json = ? "
                "WHERE key_hash = ?",
                (
                    status,
                    json.dumps(result) if result is not None else None,
                    _hash(idempotency_key),
                ),
            )
