"""Tamper-evident audit chain primitives (pure functions).

Each audit row stores ``prev_hash`` and ``event_hash = sha256(prev_hash || payload)``.
Verifying a chain only needs the stored payloads, so the check can run offline
and in the management portal.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

GENESIS_HASH = "0" * 64


class AuditChainError(ValueError):
    pass


def canonical_payload(payload: Mapping[str, Any]) -> bytes:
    """Deterministic JSON encoding used for hashing (sorted keys, no spaces)."""
    try:
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        ).encode("utf-8")
    except (TypeError, ValueError) as exc:  # pragma: no cover - defensive
        raise AuditChainError(f"payload is not JSON serialisable: {exc}") from exc


def compute_event_hash(prev_hash: str, payload: Mapping[str, Any]) -> str:
    if len(prev_hash) != 64:
        raise AuditChainError("prev_hash must be a 64 character hex digest")
    digest = hashlib.sha256()
    digest.update(prev_hash.encode("ascii"))
    digest.update(canonical_payload(payload))
    return digest.hexdigest()


@dataclass(frozen=True, slots=True)
class ChainedEvent:
    seq: int
    payload: Mapping[str, Any]
    prev_hash: str
    event_hash: str


def build_event(prev_hash: str, payload: Mapping[str, Any], *, seq: int) -> ChainedEvent:
    return ChainedEvent(
        seq=seq,
        payload=payload,
        prev_hash=prev_hash,
        event_hash=compute_event_hash(prev_hash, payload),
    )


def verify_chain(
    events: Iterable[ChainedEvent | Mapping[str, Any]],
    *,
    start_seq: int = 0,
) -> tuple[bool, int]:
    """Verify a sequence of events.

    Returns ``(ok, broken_at_index)`` where ``broken_at_index`` is ``-1`` when the
    chain is intact. Accepts :class:`ChainedEvent` objects or mappings with
    ``seq``/``payload``/``prev_hash``/``event_hash`` keys. ``start_seq`` is 1 for
    database-backed chains where the primary key starts at 1.
    """

    expected_prev = GENESIS_HASH
    for index, raw in enumerate(events):
        if isinstance(raw, ChainedEvent):
            seq, payload = raw.seq, raw.payload
            prev_hash, event_hash = raw.prev_hash, raw.event_hash
        else:
            seq = int(raw["seq"])
            payload = raw["payload"]
            prev_hash = str(raw["prev_hash"])
            event_hash = str(raw["event_hash"])
        if seq != start_seq + index:
            return False, index
        if prev_hash != expected_prev:
            return False, index
        if compute_event_hash(prev_hash, payload) != event_hash:
            return False, index
        expected_prev = event_hash
    return True, -1


@dataclass(slots=True)
class AuditChain:
    """In-memory builder, used by tests and by the append-only repository."""

    events: list[ChainedEvent] = field(default_factory=list)

    @property
    def head(self) -> str:
        return self.events[-1].event_hash if self.events else GENESIS_HASH

    def append(self, payload: Mapping[str, Any]) -> ChainedEvent:
        event = build_event(self.head, payload, seq=len(self.events))
        self.events.append(event)
        return event

    def verify(self) -> bool:
        ok, _ = verify_chain(self.events)
        return ok

    def tail(self, limit: int = 100) -> Sequence[ChainedEvent]:
        if limit <= 0:
            return ()
        return tuple(self.events[-limit:])
