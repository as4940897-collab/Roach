"""Tenants e chaves de cliente do gateway Roach (multi-tenant leve, stdlib).

- Admin (CONFIG, SHUTDOWN, DIAGNOSE, register_models) usa o token de admin
  (ROACH_ADMIN_TOKEN; ROACH_CLOUD_TOKEN continua aceito por compatibilidade).
- Cada cliente/tenant tem a propria chave `rk_<tenant>_<segredo>`; o arquivo
  guarda apenas o SHA-256 da chave (nunca o segredo em claro).
- Cota diaria por tenant (0 = ilimitada) e contador persistido em disco,
  para sobreviver a reinicio do gateway.

Arquivos padrao (sob data/ do STARK_ROOT):
    data/tenants.json        registro dos tenants (hash das chaves)
    data/tenant_usage.json   contadores diarios/totais por tenant
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import threading
import time
from dataclasses import dataclass
from pathlib import Path

_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,47}$")
PLANS = ("local", "server", "trial")


def _root() -> Path:
    from ..config import ROOT
    return ROOT


def default_tenants_path() -> Path:
    env = os.environ.get("ROACH_TENANTS_FILE")
    return Path(env) if env else _root() / "data" / "tenants.json"


def default_usage_path() -> Path:
    env = os.environ.get("ROACH_TENANT_USAGE_FILE")
    return Path(env) if env else _root() / "data" / "tenant_usage.json"


def _today() -> str:
    return time.strftime("%Y-%m-%d", time.localtime())


def _hash_key(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()


class TenantError(ValueError):
    """Tenant inexistente, duplicado ou com dados invalidos."""


@dataclass(frozen=True)
class Tenant:
    id: str
    name: str
    plan: str
    daily_requests: int
    active: bool
    created_at: int
    key_sha256: str = ""

    def public_dict(self) -> dict:
        """Versao sem segredo nem hash (para listagem/painel/log)."""
        return {"id": self.id, "name": self.name, "plan": self.plan,
                "daily_requests": self.daily_requests, "active": self.active,
                "created_at": self.created_at}


class TenantStore:
    """Registro persistente de tenants; verifica chaves por hash SHA-256."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path else default_tenants_path()
        self._lock = threading.RLock()
        self._tenants: list[Tenant] = []
        self.reload()

    def reload(self) -> None:
        with self._lock:
            self._tenants = []
            try:
                if self.path.is_file():
                    data = json.loads(self.path.read_text(encoding="utf-8"))
                    for item in data.get("tenants", []):
                        try:
                            self._tenants.append(Tenant(
                                id=str(item["id"]), name=str(item.get("name") or ""),
                                plan=str(item.get("plan") or "server"),
                                daily_requests=int(item.get("daily_requests") or 0),
                                active=bool(item.get("active", True)),
                                created_at=int(item.get("created_at") or 0),
                                key_sha256=str(item.get("key_sha256") or "")))
                        except Exception:
                            continue
            except Exception:
                self._tenants = []

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"version": 1, "tenants": [
            {**t.public_dict(), "key_sha256": t.key_sha256} for t in self._tenants]}
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        os.replace(tmp, self.path)

    def has_any(self) -> bool:
        with self._lock:
            return bool(self._tenants)

    def list(self, include_inactive: bool = False) -> list[Tenant]:
        with self._lock:
            return [t for t in self._tenants if include_inactive or t.active]

    def get(self, tenant_id: str) -> Tenant | None:
        with self._lock:
            return next((t for t in self._tenants if t.id == tenant_id), None)

    def add(self, tenant_id: str, name: str = "", plan: str = "server",
            daily_requests: int = 0) -> tuple[Tenant, str]:
        """Cria tenant e devolve (registro, chave em claro). A chave so aparece aqui."""
        if not _TENANT_RE.fullmatch(tenant_id or ""):
            raise TenantError("id de tenant invalido (2-48, a-z0-9._-)")
        if plan not in PLANS:
            raise TenantError(f"plano invalido: {plan!r} (use {', '.join(PLANS)})")
        if isinstance(daily_requests, bool) or not isinstance(daily_requests, int) \
                or daily_requests < 0:
            raise TenantError("daily_requests deve ser inteiro >= 0 (0 = ilimitado)")
        with self._lock:
            if any(t.id == tenant_id for t in self._tenants):
                raise TenantError(f"tenant ja existe: {tenant_id} (revogue antes de recriar)")
            key = f"rk_{tenant_id}_{secrets.token_urlsafe(32)}"
            tenant = Tenant(id=tenant_id, name=name or tenant_id, plan=plan,
                            daily_requests=int(daily_requests), active=True,
                            created_at=int(time.time()), key_sha256=_hash_key(key))
            self._tenants.append(tenant)
            self._save()
            return tenant, key

    def revoke(self, tenant_id: str) -> bool:
        with self._lock:
            out = []
            found = False
            for t in self._tenants:
                if t.id == tenant_id and t.active:
                    out.append(Tenant(id=t.id, name=t.name, plan=t.plan,
                                      daily_requests=t.daily_requests, active=False,
                                      created_at=t.created_at, key_sha256=t.key_sha256))
                    found = True
                else:
                    out.append(t)
            if found:
                self._tenants = out
                self._save()
            return found

    def set_daily_limit(self, tenant_id: str, daily_requests: int) -> bool:
        if isinstance(daily_requests, bool) or not isinstance(daily_requests, int) \
                or daily_requests < 0:
            raise TenantError("daily_requests deve ser inteiro >= 0 (0 = ilimitado)")
        with self._lock:
            out = []
            found = False
            for t in self._tenants:
                if t.id == tenant_id and t.active:
                    out.append(Tenant(id=t.id, name=t.name, plan=t.plan,
                                      daily_requests=int(daily_requests), active=True,
                                      created_at=t.created_at, key_sha256=t.key_sha256))
                    found = True
                else:
                    out.append(t)
            if found:
                self._tenants = out
                self._save()
            return found

    def verify(self, token: str | None) -> Tenant | None:
        """Devolve o tenant ativo dono do token, ou None (comparacao por hash)."""
        if not token:
            return None
        digest = _hash_key(token)
        with self._lock:
            for t in self._tenants:
                if t.active and t.key_sha256 and hmac.compare_digest(t.key_sha256, digest):
                    return t
        return None


class TenantUsage:
    """Contador diario persistido por tenant (data/tenant_usage.json)."""

    def __init__(self, path: str | os.PathLike | None = None):
        self.path = Path(path) if path else default_usage_path()
        self._lock = threading.RLock()
        self._state = {"version": 1, "day": _today(), "daily": {}, "totals": {}}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.is_file():
                data = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(data, dict):
                    self._state = {
                        "version": 1,
                        "day": str(data.get("day") or _today()),
                        "daily": dict(data.get("daily") or {}),
                        "totals": dict(data.get("totals") or {}),
                    }
        except Exception:
            pass

    def _roll(self) -> None:
        today = _today()
        if self._state.get("day") != today:
            self._state["day"] = today
            self._state["daily"] = {}

    def _save(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._state, ensure_ascii=False, indent=2),
                           encoding="utf-8")
            os.replace(tmp, self.path)
        except Exception:
            pass  # metering quebrado nunca derruba o gateway

    def consume(self, tenant_id: str, daily_limit: int = 0) -> tuple[bool, int]:
        """Conta +1 se permitido. daily_limit <= 0 significa ilimitado."""
        with self._lock:
            self._roll()
            used = int(self._state["daily"].get(tenant_id, 0))
            if daily_limit > 0 and used >= daily_limit:
                return False, used
            self._state["daily"][tenant_id] = used + 1
            self._state["totals"][tenant_id] = int(self._state["totals"].get(tenant_id, 0)) + 1
            self._save()
            return True, used + 1

    def snapshot(self) -> dict:
        with self._lock:
            self._roll()
            return {"day": self._state["day"], "daily": dict(self._state["daily"]),
                    "totals": dict(self._state["totals"])}


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="roach-tenants",
                                 description="Tenants e chaves de cliente do gateway Roach")
    ap.add_argument("--file", default=None, help="arquivo de tenants (padrao data/tenants.json)")
    ap.add_argument("--usage-file", default=None, help="arquivo de uso (padrao data/tenant_usage.json)")
    sub = ap.add_subparsers(dest="cmd")
    p_add = sub.add_parser("add", help="cria tenant e imprime a chave (uma unica vez)")
    p_add.add_argument("id")
    p_add.add_argument("--name", default="")
    p_add.add_argument("--plan", default="server", choices=PLANS)
    p_add.add_argument("--daily", type=int, default=0, help="limite diario (0 = ilimitado)")
    p_list = sub.add_parser("list", help="lista tenants")
    p_list.add_argument("--all", action="store_true", help="inclui revogados")
    p_rev = sub.add_parser("revoke", help="revoga a chave de um tenant")
    p_rev.add_argument("id")
    p_lim = sub.add_parser("limit", help="altera o limite diario de um tenant")
    p_lim.add_argument("id")
    p_lim.add_argument("--daily", type=int, required=True)
    sub.add_parser("usage", help="mostra contadores de uso")
    args = ap.parse_args(argv)

    if args.cmd == "usage":
        print(json.dumps(TenantUsage(args.usage_file).snapshot(), ensure_ascii=False, indent=2))
        return 0
    store = TenantStore(args.file)
    if args.cmd == "add":
        try:
            tenant, key = store.add(args.id, name=args.name, plan=args.plan,
                                    daily_requests=args.daily)
        except TenantError as e:
            print(f"[roach-tenants] {e}")
            return 2
        print(f"[roach-tenants] tenant criado: {tenant.id} plano={tenant.plan} "
              f"limite_diario={tenant.daily_requests or 'ilimitado'}")
        print("CHAVE (guarde agora; nao sera exibida de novo):")
        print(key)
        return 0
    if args.cmd == "list":
        for t in store.list(include_inactive=args.all):
            print(f"{t.id}\tplano={t.plan}\tlimite={t.daily_requests or 'ilimitado'}"
                  f"\tativo={'sim' if t.active else 'nao'}\tnome={t.name}")
        return 0
    if args.cmd == "revoke":
        ok = store.revoke(args.id)
        print("[roach-tenants] revogado" if ok else "[roach-tenants] tenant ativo nao encontrado")
        return 0 if ok else 1
    if args.cmd == "limit":
        try:
            ok = store.set_daily_limit(args.id, args.daily)
        except TenantError as e:
            print(f"[roach-tenants] {e}")
            return 2
        print("[roach-tenants] limite atualizado" if ok else "[roach-tenants] tenant nao encontrado")
        return 0 if ok else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
