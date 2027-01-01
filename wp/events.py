"""In-memory ring of operational events for the dashboard (0.6.0).

The dashboard's events table shows what CHANGED recently: backend state
transitions (sleep/wake, offline/online, enabled/disabled) and admin config
changes. None of it is stored - the ring is the whole history, and a restart
starts empty like every other runtime fact (learned stats aside).

Rules for anything added here:
  - text must stay secret-free: the log is served on the PUBLIC dashboard
    endpoint, so it may name backends and field names but never values that
    could carry credentials (never log an api_key, a password or a full
    settings dump - field NAMES only).
  - add() never raises: a cosmetic log must not be able to break a state
    transition or an admin mutation.
"""
from __future__ import annotations

import time
from collections import deque

CAP = 200          # events kept; the table renders the newest ~50


class EventLog:
    """Fixed-capacity ring of {"ts", "kind", "backend", "text"} dicts.

    kind: "state"   - backend state transition (carries from/to as well)
          "config"  - admin add/edit/delete of a backend or a settings change
          "stats"   - learned-stats reset (deliberate admin action) or a
                      seed-divergence warning (fleet audit 2027-01-01)
    """

    def __init__(self, cap: int = CAP):
        self._events: deque = deque(maxlen=cap)

    def add(self, kind: str, text: str, backend: str | None = None,
            frm: str | None = None, to: str | None = None) -> None:
        try:
            self._events.append({"ts": time.time(), "kind": kind,
                                 "backend": backend, "text": text,
                                 "from": frm, "to": to})
        except Exception:  # noqa: BLE001 - a log line must never raise
            pass

    def recent(self, limit: int = 100) -> list[dict]:
        """Newest-first copy (the dashboard renders most-recent first)."""
        return list(self._events)[-limit:][::-1]

    def __len__(self) -> int:
        return len(self._events)