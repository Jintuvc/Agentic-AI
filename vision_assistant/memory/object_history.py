"""Rolling log of every detection, queryable by label and time window."""

from __future__ import annotations
import threading
import time
from collections import deque, defaultdict
from dataclasses import dataclass
from typing import List, Optional

from config import HISTORY_MAXLEN, HISTORY_DEFAULT_WINDOW_SECONDS


@dataclass
class HistoryEntry:
    label: str
    first_seen: float
    last_seen: float
    occurrences: int

    def seconds_ago(self) -> int:
        return int(time.time() - self.last_seen)

    def to_dict(self):
        return {
            "label": self.label,
            "first_seen": self.first_seen,
            "last_seen": self.last_seen,
            "occurrences": self.occurrences,
            "last_seen_seconds_ago": self.seconds_ago(),
        }


class ObjectHistory:
    """Thread-safe rolling history of detections."""

    def __init__(self, maxlen: int = HISTORY_MAXLEN):
        self._lock = threading.Lock()
        # Each entry: {"label": str, "timestamp": float}
        self._log: deque = deque(maxlen=maxlen)

    # ------------------------------------------------------------------ #
    #  Write                                                               #
    # ------------------------------------------------------------------ #

    def record(self, label: str, timestamp: Optional[float] = None):
        ts = timestamp if timestamp is not None else time.time()
        with self._lock:
            self._log.append({"label": label, "timestamp": ts})

    def record_all(self, labels: List[str]):
        ts = time.time()
        with self._lock:
            for label in labels:
                self._log.append({"label": label, "timestamp": ts})

    # ------------------------------------------------------------------ #
    #  Read                                                                #
    # ------------------------------------------------------------------ #

    def query(
        self,
        label: Optional[str] = None,
        since_seconds: float = HISTORY_DEFAULT_WINDOW_SECONDS,
        limit: int = 20,
    ) -> List[HistoryEntry]:
        """Return grouped history entries for the given time window."""
        cutoff = time.time() - since_seconds
        with self._lock:
            snapshot = list(self._log)

        # Filter by time and optional label
        filtered = [
            e for e in snapshot
            if e["timestamp"] >= cutoff
            and (label is None or e["label"].lower() == label.lower())
        ]

        # Group by label
        groups: dict[str, dict] = defaultdict(lambda: {"first": float("inf"), "last": 0.0, "count": 0})
        for e in filtered:
            g = groups[e["label"]]
            g["first"] = min(g["first"], e["timestamp"])
            g["last"] = max(g["last"], e["timestamp"])
            g["count"] += 1

        entries = [
            HistoryEntry(
                label=lbl,
                first_seen=g["first"],
                last_seen=g["last"],
                occurrences=g["count"],
            )
            for lbl, g in groups.items()
        ]

        # Sort by most recently seen, apply limit
        entries.sort(key=lambda e: e.last_seen, reverse=True)
        return entries[:limit]

    def get_last_seen(self, label: str) -> Optional[float]:
        """Return timestamp of the most recent sighting of a label, or None."""
        with self._lock:
            for entry in reversed(self._log):
                if entry["label"].lower() == label.lower():
                    return entry["timestamp"]
        return None

    def format_summary(self, since_seconds: float = 120) -> str:
        """Human-readable summary of recent history."""
        entries = self.query(since_seconds=since_seconds)
        if not entries:
            return "No objects recorded in recent history."
        parts = []
        for e in entries:
            ago = e.seconds_ago()
            parts.append(f"{e.label} (seen {e.occurrences}x, last {ago}s ago)")
        return "Recent history: " + ", ".join(parts)
