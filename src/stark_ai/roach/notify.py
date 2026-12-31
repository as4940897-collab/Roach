"""Sistema de notificacoes do Roach — paralelo ao Stark AI, sem acoplar os dois.

O nucleo publica eventos (modelo carregado/expelido, termico, circuito, web,
morto-detectado); o host distribui p/ quem assinou (UI, CLI, log em disco).
Persistencia em JSONL com payload ja filtrado pelo emissor (nada sensivel:
consultas web entram so como hash — ver web.audit_web).
"""
import json
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, field
from pathlib import Path

from ..config import ROOT

LOG_PATH = ROOT / "logs" / "notifications.log"
MAX_LOG_BYTES = 2_000_000
LEVELS = ("info", "warn", "crit")


@dataclass
class Notification:
    id: int
    ts: float
    level: str
    source: str
    title: str
    message: str
    data: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


class NotificationBus:
    def __init__(self, maxlen: int = 200, log_path: Path | None = LOG_PATH):
        self._items: deque[Notification] = deque(maxlen=maxlen)
        self._lock = threading.Lock()
        self._next = 1
        self._subs: list = []
        self._log_path = log_path

    def subscribe(self, callback) -> None:
        with self._lock:
            self._subs.append(callback)

    def publish(self, level: str, source: str, title: str, message: str,
                data: dict | None = None) -> Notification:
        with self._lock:
            n = Notification(id=self._next, ts=time.time(),
                             level=level if level in LEVELS else "info",
                             source=source, title=title, message=message,
                             data=data or {})
            self._next += 1
            self._items.append(n)
            subs = list(self._subs)
        if self._log_path is not None:
            try:
                self._log_path.parent.mkdir(parents=True, exist_ok=True)
                # rotacao simples em 2 MB: o log nunca cresce sem limite
                if self._log_path.exists() and \
                        self._log_path.stat().st_size > MAX_LOG_BYTES:
                    self._log_path.replace(self._log_path.with_name(
                        self._log_path.stem + ".old" + self._log_path.suffix))
                with open(self._log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(n.to_dict(), ensure_ascii=False) + "\n")
            except Exception:
                pass
        for cb in subs:
            try:
                cb(n)
            except Exception:
                pass  # assinante quebrado nunca derruba o barramento
        return n

    def history(self, since: int = 0, limit: int = 100) -> list[dict]:
        with self._lock:
            items = [n for n in self._items if n.id > since]
        return [n.to_dict() for n in items[-limit:]]
