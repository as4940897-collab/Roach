"""Braco SENTINEL do Roach / CyberCoder Enterprise (versao privada, defensiva).

Monitora os logs e fluxos do PROPRIO ambiente do cliente (servidores e
estacoes onde o Roach esta instalado): recebe eventos JSONL dos coletores
locais (firewall, IdP, SO, aplicacoes) e detecta padroes com regras
deterministicas — forca bruta, credential stuffing, varredura de portas,
egresso volumoso, escalacao de privilegio, ferramenta de seguranca
desativada, malware/suspeita, acesso sensivel compartilhado.

Limites por desenho (produto vendavel e legal):
- so observa dados do proprio perimetro; nenhum alvo externo e' sondado,
  atacado ou "neutralizado"; nao ha quebra de cripto de VPN nem
  desanonimizacao — IP e' apenas o que ja consta nos logs do cliente;
- acoes sao RECOMENDACOES de contencao dentro da infra propria
  (bloquear origem no proprio firewall, isolar host afetado, revogar
  sessoes, snapshot forense); as disruptivas exigem aprovacao humana;
  este modulo nunca as executa sozinho;
- dados ficam na maquina do cliente (data/sentinel_incidents.json).

Uso no nucleo: tipo SENTINEL (admin-only no gateway). Direto:
    python -m stark_ai.roach.sentinel analyze eventos.jsonl [--save]
"""
from __future__ import annotations

import ipaddress
import json
import os
import threading
import uuid
from collections import Counter, defaultdict
from datetime import date, datetime
from pathlib import Path

MAX_EVENTS_BYTES = 64_000_000
INCIDENT_STATUSES = ("open", "acknowledged", "contained", "closed", "false_positive")

DEFAULTS = {
    "brute_force_threshold": 10,
    "stuffing_threshold": 10,
    "stuffing_users": 5,
    "scan_ports": 15,
    "egress_bytes": 100_000_000,
    "shared_users_ips": 5,
}

_PRIV_EVENTS = {"privilege_escalation", "security_tool_disabled", "config_change_security"}
_MALWARE_EVENTS = {"malware_detected", "suspicious_process"}


class SentinelError(ValueError):
    """Entrada/incidente invalido (mensagem legivel, PT-BR)."""


def _parse_ts(value, fallback_idx: int) -> datetime:
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value))
    if isinstance(value, str) and value.strip():
        try:
            return datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
        except ValueError:
            pass
    return datetime(1970, 1, 1)


def _ip_kind(ip: str) -> str:
    try:
        addr = ipaddress.ip_address(ip)
    except ValueError:
        return "invalido"
    if addr.is_private:
        return "rede_privada"
    if addr.is_loopback:
        return "loopback"
    return "externa_observada_nos_logs"


def load_events(path: str | os.PathLike) -> tuple[list[dict], list[dict]]:
    """Le JSONL de eventos (schema minimo no docstring do modulo)."""
    p = Path(path)
    if not p.is_file():
        raise SentinelError(f"arquivo de eventos nao encontrado: {p}")
    if p.stat().st_size > MAX_EVENTS_BYTES:
        raise SentinelError(f"arquivo grande demais (>{MAX_EVENTS_BYTES} bytes): {p.name}")
    events, invalid = [], []
    for lineno, line in enumerate(
            p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as e:
            invalid.append({"line": lineno, "error": f"JSON invalido: {e}"})
            continue
        if not isinstance(row, dict) or not str(row.get("type") or "").strip():
            invalid.append({"line": lineno, "error": "evento sem type"})
            continue
        ev = {
            "line": lineno,
            "ts": str(row.get("ts") or ""),
            "when": _parse_ts(row.get("ts"), lineno),
            "type": str(row["type"]).strip().lower(),
            "source_ip": str(row.get("source_ip") or row.get("src_ip") or "").strip(),
            "user": str(row.get("user") or "").strip(),
            "host": str(row.get("host") or "").strip(),
            "dest_ip": str(row.get("dest_ip") or row.get("dst_ip") or "").strip(),
            "dest_port": row.get("dest_port") or row.get("dst_port"),
            "bytes_out": int(row["bytes_out"]) if str(row.get("bytes_out") or "").isdigit() else 0,
        }
        events.append(ev)
    events.sort(key=lambda e: e["when"])
    return events, invalid


def _actions(*specs) -> list[dict]:
    """Recomendacoes SEMPRE dentro do perimetro proprio do cliente."""
    out = []
    for action, target, approval in specs:
        out.append({"action": action, "target": target,
                    "scope": "perimetro_proprio_do_cliente",
                    "requires_approval": bool(approval)})
    return out


def _incident(rule, severity, title, key, evs, actions, detail) -> dict:
    stamps = [e["ts"] for e in evs if e["ts"]]
    return {
        "id": f"inc-{uuid.uuid4().hex[:8]}",
        "rule": rule, "severity": severity, "title": title,
        "status": "open",
        "created_at": date.today().isoformat(),
        "first_seen": stamps[0] if stamps else None,
        "last_seen": stamps[-1] if stamps else None,
        "count": len(evs),
        "key": key,
        "source_ip": evs[0]["source_ip"] if evs else "",
        "source_kind": _ip_kind(evs[0]["source_ip"]) if evs else "",
        "user": next((e["user"] for e in evs if e["user"]), ""),
        "host": next((e["host"] for e in evs if e["host"]), ""),
        "detail": detail,
        "evidence_lines": [e["line"] for e in evs[:10]],
        "recommended_actions": actions,
    }


def analyze_events(path: str | os.PathLike, config: dict | None = None) -> dict:
    """Analisa os eventos do cliente e devolve incidentes (recomendacoes, sem executar)."""
    cfg = {**DEFAULTS, **(config or {})}
    events, invalid = load_events(path)
    incidents: list[dict] = []

    def grouped(types, keyfn):
        g: dict[str, list[dict]] = defaultdict(list)
        for e in events:
            if e["type"] in types:
                g[keyfn(e)].append(e)
        return g

    # forca bruta: muitas falhas de auth mesma origem+usuario
    for key, evs in grouped({"auth_failed"}, lambda e: f"{e['source_ip']}|{e['user']}").items():
        if len(evs) >= int(cfg["brute_force_threshold"]):
            sev = "crit" if len(evs) >= 50 else "high"
            incidents.append(_incident(
                "brute_force", sev, "Forca bruta de autenticacao suspeita", key, evs,
                _actions(("notify_soc", "equipe_soc_interna", False),
                         ("block_source_at_own_firewall", evs[0]["source_ip"], True),
                         ("revoke_user_sessions", evs[0]["user"], True),
                         ("force_password_reset_and_mfa_review", evs[0]["user"], True)),
                f"{len(evs)} falhas de auth da mesma origem/usuario."))
    # credential stuffing: mesma origem, muitas falhas e muitos usuarios
    for key, evs in grouped({"auth_failed"}, lambda e: e["source_ip"]).items():
        users = {e["user"] for e in evs if e["user"]}
        if len(evs) >= int(cfg["stuffing_threshold"]) and len(users) >= int(cfg["stuffing_users"]):
            incidents.append(_incident(
                "credential_stuffing", "crit", "Credential stuffing suspeito", key, evs,
                _actions(("notify_soc", "equipe_soc_interna", False),
                         ("block_source_at_own_firewall", key, True)),
                f"{len(evs)} falhas de {len(users)} usuarios distintos da mesma origem."))
    # varredura de portas observada nos fluxos do proprio ambiente
    ports_by_src: dict[str, set] = defaultdict(set)
    flows_by_src: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if e["type"] == "flow" and e["source_ip"]:
            flows_by_src[e["source_ip"]].append(e)
            if e["dest_port"]:
                ports_by_src[e["source_ip"]].add(str(e["dest_port"]))
    for src, ports in ports_by_src.items():
        if len(ports) >= int(cfg["scan_ports"]):
            incidents.append(_incident(
                "port_scan_suspect", "high", "Varredura de portas suspeita (nos proprios fluxos)",
                src, flows_by_src[src][:int(cfg["scan_ports"]) + 5],
                _actions(("notify_soc", "equipe_soc_interna", False),
                         ("block_source_at_own_firewall", src, True)),
                f"origem acessou {len(ports)} portas distintas no ambiente monitorado."))
    # egresso volumoso num unico fluxo para fora
    for e in events:
        if e["bytes_out"] >= int(cfg["egress_bytes"]):
            incidents.append(_incident(
                "large_egress", "high", "Egresso volumoso suspeito", e["host"] or e["source_ip"], [e],
                _actions(("notify_soc", "equipe_soc_interna", False),
                         ("snapshot_affected_host_for_forensics", e["host"], True),
                         ("isolate_affected_host", e["host"], True)),
                f"fluxo de {e['bytes_out']} bytes de saida (host {e['host'] or '?'})."))
    # escalacao de privilegio / seguranca desativada / malware
    for types, rule, sev, title in (
            (_PRIV_EVENTS, "privilege_or_security_change", "crit",
             "Mudanca sensivel de privilegio/seguranca"),
            (_MALWARE_EVENTS, "malware_indicator", "high", "Indicador de malware/processo suspeito")):
        for e in events:
            if e["type"] in types:
                incidents.append(_incident(
                    rule, sev, title, f"{e['type']}|{e['host']}|{e['user']}", [e],
                    _actions(("notify_soc", "equipe_soc_interna", False),
                             ("snapshot_affected_host_for_forensics", e["host"], True),
                             ("isolate_affected_host", e["host"], True)),
                    f"evento {e['type']} no host {e['host'] or '?'} (usuario {e['user'] or '-'})."))
    # mesmo usuario autenticando de muitas origens (conta compartilhada?)
    ips_by_user: dict[str, list[dict]] = defaultdict(list)
    for e in events:
        if e["type"] == "auth_success" and e["user"] and e["source_ip"]:
            ips_by_user[e["user"]].append(e)
    for user, evs in ips_by_user.items():
        ips = {e["source_ip"] for e in evs}
        if len(ips) >= int(cfg["shared_users_ips"]):
            incidents.append(_incident(
                "shared_account_suspect", "warn", "Mesmo usuario de muitas origens", user, evs,
                _actions(("notify_soc", "equipe_soc_interna", False),
                         ("force_password_reset_and_mfa_review", user, True)),
                f"usuario autenticou de {len(ips)} origens distintas nos eventos."))
    by_sev = Counter(i["severity"] for i in incidents)
    return {
        "ok": True,
        "path": str(path),
        "events": len(events),
        "invalid_total": len(invalid),
        "invalid": invalid[:20],
        "incidents": incidents,
        "summary": {"total": len(incidents), "crit": by_sev.get("crit", 0),
                    "high": by_sev.get("high", 0), "warn": by_sev.get("warn", 0)},
        "note": "incidentes sao recomendacoes de contencao no perimetro proprio; "
                "nenhuma acao e' executada automaticamente e nenhum alvo externo e' atacado.",
    }


class SentinelStore:
    """Registro duravel de incidentes (data/sentinel_incidents.json)."""

    def __init__(self, path: str | os.PathLike | None = None):
        if path is None:
            from ..config import ROOT
            path = ROOT / "data" / "sentinel_incidents.json"
        self.path = Path(path)
        self._lock = threading.Lock()
        self._incidents: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.is_file():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("incidents"), dict):
                    self._incidents = raw["incidents"]
        except Exception:
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"incidents": self._incidents}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def save_incidents(self, incidents: list[dict]) -> list[dict]:
        with self._lock:
            for inc in incidents:
                self._incidents[inc["id"]] = inc
            self._save()
        return incidents

    def get(self, ref: str) -> dict:
        ref = str(ref).strip().lower()
        for iid, inc in self._incidents.items():
            if iid.lower() == ref or iid.lower().startswith(ref):
                return inc
        raise SentinelError(f"incidente nao encontrado: {ref!r}")

    def list(self, status: str = "") -> list[dict]:
        with self._lock:
            items = sorted(self._incidents.values(), key=lambda i: (i["created_at"], i["id"]))
        return [i for i in items if not status or i.get("status") == status]

    def set_status(self, ref: str, status: str) -> dict:
        status = str(status).strip().lower()
        if status not in INCIDENT_STATUSES:
            raise SentinelError(f"status invalido: {status!r} (use {list(INCIDENT_STATUSES)})")
        inc = self.get(ref)
        inc["status"] = status
        inc["updated_at"] = date.today().isoformat()
        with self._lock:
            self._save()
        return inc


def main(argv: list[str] | None = None) -> int:
    """CLI: analyze <eventos.jsonl> [--save]"""
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="roach-sentinel",
                                 description="Sentinel Enterprise: incidentes a partir dos proprios logs (so recomenda)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("analyze", help="analisa eventos JSONL do proprio ambiente")
    p.add_argument("events")
    p.add_argument("--save", action="store_true", help="persiste incidentes em data/sentinel_incidents.json")
    args = ap.parse_args(argv)
    try:
        report = analyze_events(args.events)
        if args.save:
            SentinelStore().save_incidents(report["incidents"])
        print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
        return 0
    except SentinelError as e:
        print(f"[roach-sentinel] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
