"""Licenciamento offline do Roach — assinatura Ed25519 em Python puro (stdlib).

Formato do arquivo/token de licenca (texto de uma linha):

    STARK1.<payload_b64url>.<assinatura_b64url>

O payload e' JSON canonico (sort_keys, separadores compactos, UTF-8) com:
    v, id, tenant, plan, iat, exp (epoch ou null), limits (opcional)

A chave publica de producao fica embutida neste modulo; a chave privada NUNCA
entra no repositorio (e' usada apenas por `scripts/roach_issue_license.py`).
Sem licenca valida, o Roach opera no plano gratuito transparente (temp2).
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# Ed25519 (RFC 8032) — verificacao e assinatura deterministicas, stdlib apenas
# ---------------------------------------------------------------------------
_P = 2 ** 255 - 19
_L = 2 ** 252 + 27742317777372353535851937790883648493
_D = (-121665 * pow(121666, _P - 2, _P)) % _P
_I = pow(2, (_P - 1) // 4, _P)


def _sha512(data: bytes) -> bytes:
    return hashlib.sha512(data).digest()


def _xrecover(y: int) -> int:
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    x = pow(xx, (_P + 3) // 8, _P)
    if (x * x - xx) % _P != 0:
        x = (x * _I) % _P
    if x % 2 != 0:
        x = _P - x
    return x


_BY = (4 * pow(5, _P - 2, _P)) % _P
_BX = _xrecover(_BY)
_B = (_BX, _BY, 1, (_BX * _BY) % _P)  # coordenadas estendidas (X, Y, Z, T)


def _edwards_add(P, Q):
    X1, Y1, Z1, T1 = P
    X2, Y2, Z2, T2 = Q
    A = (Y1 - X1) * (Y2 - X2) % _P
    B = (Y1 + X1) * (Y2 + X2) % _P
    C = T1 * 2 * _D * T2 % _P
    D = Z1 * 2 * Z2 % _P
    E = (B - A) % _P
    F = (D - C) % _P
    G = (D + C) % _P
    H = (B + A) % _P
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _edwards_double(P):
    X1, Y1, Z1, _T1 = P
    A = X1 * X1 % _P
    B = Y1 * Y1 % _P
    C = 2 * Z1 * Z1 % _P
    D = -A % _P
    E = ((X1 + Y1) * (X1 + Y1) - A - B) % _P
    G = (D + B) % _P
    F = (G - C) % _P
    H = (D - B) % _P
    return (E * F % _P, G * H % _P, F * G % _P, E * H % _P)


def _scalarmult(P, e: int):
    Q = (0, 1, 1, 0)
    R = P
    while e > 0:
        if e & 1:
            Q = _edwards_add(Q, R)
        R = _edwards_double(R)
        e >>= 1
    return Q


def _encode_point(P) -> bytes:
    X, Y, Z, _T = P
    zi = pow(Z, _P - 2, _P)
    x = X * zi % _P
    y = Y * zi % _P
    return (y | ((x & 1) << 255)).to_bytes(32, "little")


def _decode_point(data: bytes):
    if len(data) != 32:
        raise ValueError("ponto Ed25519 com tamanho invalido")
    v = int.from_bytes(data, "little")
    y = v & ((1 << 255) - 1)
    sign = v >> 255
    if y >= _P:
        raise ValueError("ponto Ed25519 fora do corpo")
    xx = (y * y - 1) * pow(_D * y * y + 1, _P - 2, _P) % _P
    if xx == 0:
        if sign:
            raise ValueError("ponto Ed25519 invalido")
        x = 0
    else:
        x = pow(xx, (_P + 3) // 8, _P)
        if (x * x - xx) % _P != 0:
            x = x * _I % _P
        if (x * x - xx) % _P != 0:
            raise ValueError("ponto Ed25519 invalido")
        if (x & 1) != sign:
            x = _P - x
    return (x, y, 1, x * y % _P)


def ed25519_public_key(seed: bytes) -> bytes:
    """Chave publica (32 bytes) a partir da semente privada (32 bytes)."""
    if len(seed) != 32:
        raise ValueError("semente Ed25519 deve ter 32 bytes")
    h = _sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    return _encode_point(_scalarmult(_B, a))


def ed25519_sign(seed: bytes, msg: bytes) -> bytes:
    """Assinatura Ed25519 (64 bytes), RFC 8032, deterministica."""
    if len(seed) != 32:
        raise ValueError("semente Ed25519 deve ter 32 bytes")
    h = _sha512(seed)
    a = int.from_bytes(h[:32], "little")
    a &= (1 << 254) - 8
    a |= 1 << 254
    prefix = h[32:]
    pub = _encode_point(_scalarmult(_B, a))
    r = int.from_bytes(_sha512(prefix + msg), "little") % _L
    R = _encode_point(_scalarmult(_B, r))
    k = int.from_bytes(_sha512(R + pub + msg), "little") % _L
    S = (r + k * a) % _L
    return R + S.to_bytes(32, "little")


def ed25519_verify(pub: bytes, msg: bytes, sig: bytes) -> bool:
    """True se a assinatura (64 bytes) e' valida para pub (32) e msg."""
    if len(pub) != 32 or len(sig) != 64:
        return False
    try:
        A = _decode_point(pub)
        R = _decode_point(sig[:32])
    except ValueError:
        return False
    S = int.from_bytes(sig[32:], "little")
    if S >= _L:
        return False
    k = int.from_bytes(_sha512(sig[:32] + pub + msg), "little") % _L
    lhs = _scalarmult(_B, S)
    rhs = _edwards_add(R, _scalarmult(A, k))
    X1, Y1, Z1, _ = lhs
    X2, Y2, Z2, _ = rhs
    return (X1 * Z2 - X2 * Z1) % _P == 0 and (Y1 * Z2 - Y2 * Z1) % _P == 0


# ---------------------------------------------------------------------------
# Licenca do Roach
# ---------------------------------------------------------------------------
DEFAULT_PUBLIC_KEY_HEX = "3ccb8c27c7f1d1446ef5c9158173dd67d59c5a3f889bd2c59682815f81aaa304"

PLAN_LABELS = {
    "free": "Gratuito",
    "web": "Roach Web",
    "server": "Roach Servidor",
    "server_support": "Roach Servidor + Suporte 24h",
    "cloud": "Roach Nuvem",
    "trial": "Avaliação",
}

# requires_exp: planos anuais precisam de validade; web e' compra unica.
PLANS = {
    "web": {"server": False, "support_24h": False, "requires_exp": False},
    "server": {"server": True, "support_24h": False, "requires_exp": True},
    "server_support": {"server": True, "support_24h": True, "requires_exp": True},
    "cloud": {"server": True, "support_24h": True, "requires_exp": False},
    "trial": {"server": True, "support_24h": False, "requires_exp": True},
}

_TENANT_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,63}$")
_LICENSE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{2,79}$")
_PREFIX = "STARK1"


class LicenseError(ValueError):
    """Licenca ausente, malformada, expirada ou com assinatura invalida."""


@dataclass(frozen=True)
class LicenseState:
    """Estado efetivo da licenca (sempre presente; plano free quando invalida)."""

    active: bool
    plan: str
    tenant: str | None
    license_id: str | None
    expires_at: int | None
    reason: str
    source: str | None = None
    server_allowed: bool = False
    support_24h: bool = False
    daily_limit: int = 200  # 0 = ilimitado (planos pagos); free = limite diario

    @property
    def plan_label(self) -> str:
        return PLAN_LABELS.get(self.plan, self.plan)

    def public_dict(self) -> dict:
        """Versao para /health, STATUS e painel — nunca expoe a chave/token."""
        expires_date = None
        if self.expires_at:
            expires_date = time.strftime("%Y-%m-%d", time.gmtime(self.expires_at))
        return {
            "active": self.active,
            "plan": self.plan,
            "plan_label": self.plan_label,
            "tenant": self.tenant,
            "license_id": self.license_id,
            "expires_at": self.expires_at,
            "expires_date": expires_date,
            "reason": self.reason,
            "source": self.source,
            "server_allowed": self.server_allowed,
            "support_24h": self.support_24h,
            "daily_limit": self.daily_limit if self.daily_limit > 0 else None,
        }


def _free_daily_limit() -> int:
    # 0/negativo/invalido cai no padrao 200: ambiente nunca libera ilimitado no gratuito.
    raw = os.environ.get("ROACH_FREE_DAILY_LIMIT", "200")
    try:
        v = int(raw)
    except (TypeError, ValueError):
        return 200
    return v if v > 0 else 200


def _free_state(reason: str, tenant: str | None = None,
                license_id: str | None = None, expires_at: int | None = None,
                source: str | None = None) -> LicenseState:
    return LicenseState(active=False, plan="free", tenant=tenant,
                        license_id=license_id, expires_at=expires_at,
                        reason=reason, source=source,
                        daily_limit=_free_daily_limit())


def _b64e(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    pad = "=" * (-len(text) % 4)
    try:
        return base64.urlsafe_b64decode(text + pad)
    except Exception as e:
        raise LicenseError("licenca com codificacao invalida") from e


def _canonical_payload(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def validate_license_payload(payload: dict, now: int | None = None) -> bool:
    """Valida campos e validade; retorna True se expirada, lanca LicenseError."""
    if not isinstance(payload, dict):
        raise LicenseError("payload da licenca invalido")
    if payload.get("v") != 1:
        raise LicenseError("versao de licenca nao suportada")
    lid = payload.get("id")
    if not isinstance(lid, str) or not _LICENSE_ID_RE.fullmatch(lid):
        raise LicenseError("id de licenca invalido")
    tenant = payload.get("tenant")
    if not isinstance(tenant, str) or not _TENANT_RE.fullmatch(tenant):
        raise LicenseError("tenant invalido (use a-z0-9._-, 2-64)")
    plan = payload.get("plan")
    if plan not in PLANS:
        raise LicenseError(f"plano desconhecido: {plan!r}")
    spec = PLANS[plan]
    exp = payload.get("exp")
    if exp is not None and (isinstance(exp, bool) or not isinstance(exp, int)):
        raise LicenseError("validade da licenca invalida")
    if spec["requires_exp"] and exp is None:
        raise LicenseError(f"plano {plan} exige validade (exp)")
    limits = payload.get("limits") or {}
    if not isinstance(limits, dict):
        raise LicenseError("limits da licenca invalido")
    if "daily_requests" in limits:
        dr = limits["daily_requests"]
        if isinstance(dr, bool) or not isinstance(dr, int) or dr < 0:
            raise LicenseError("limits.daily_requests invalido")
    iat = payload.get("iat")
    if iat is not None and (isinstance(iat, bool) or not isinstance(iat, int)):
        raise LicenseError("iat da licenca invalido")
    now = int(time.time()) if now is None else int(now)
    if exp is not None and exp <= now:
        return True  # expirada (assinatura ainda pode ser valida)
    return False


def issue_license(private_seed: bytes, tenant: str, plan: str,
                  expires_at: int | None = None, license_id: str | None = None,
                  issued_at: int | None = None,
                  daily_requests: int | None = None) -> str:
    """Gera um token de licenca assinado (uso interno/scripts de emissao)."""
    import uuid

    now = int(time.time()) if issued_at is None else int(issued_at)
    payload: dict = {
        "v": 1,
        "id": license_id or f"lic-{uuid.uuid4().hex[:12]}",
        "tenant": tenant,
        "plan": plan,
        "iat": now,
        "exp": expires_at,
    }
    if daily_requests is not None:
        payload["limits"] = {"daily_requests": int(daily_requests)}
    # Valida regras (inclusive obrigatoriedade de exp por plano)
    if tenant and not _TENANT_RE.fullmatch(tenant):
        raise LicenseError("tenant invalido (use a-z0-9._-, 2-64)")
    if plan not in PLANS:
        raise LicenseError(f"plano desconhecido: {plan!r}")
    if PLANS[plan]["requires_exp"] and expires_at is None:
        raise LicenseError(f"plano {plan} exige validade (exp)")
    if expires_at is not None and expires_at <= now:
        raise LicenseError("validade da licenca ja passou")
    validate_license_payload(payload, now=now)
    body = _canonical_payload(payload)
    sig = ed25519_sign(private_seed, body)
    return f"{_PREFIX}.{_b64e(body)}.{_b64e(sig)}"


def _parse_token(token: str) -> tuple[dict, bytes, bytes]:
    raw = token.strip()
    if raw.startswith("{"):
        try:
            obj = json.loads(raw)
        except Exception as e:
            raise LicenseError("arquivo de licenca malformado") from e
        raw = str(obj.get("token", "")).strip() if isinstance(obj, dict) else ""
    parts = raw.split(".")
    if len(parts) != 3 or parts[0] != _PREFIX:
        raise LicenseError("formato de licenca invalido (esperado STARK1.payload.sig)")
    body = _b64d(parts[1])
    sig = _b64d(parts[2])
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception as e:
        raise LicenseError("payload da licenca ilegivel") from e
    return payload, body, sig


def _public_key_bytes(public_key_hex: str | None) -> bytes:
    # A chave publica de producao fica embutida; o parametro serve a testes e
    # emissoes internas. Variavel de ambiente NAO sobrescreve: permitir que o
    # cliente injete a propria chave anularia a verificacao offline.
    hx = (public_key_hex or DEFAULT_PUBLIC_KEY_HEX or "").strip().lower()
    if not hx or hx.startswith("__"):
        raise LicenseError("chave publica de licenca nao configurada")
    try:
        return bytes.fromhex(hx)
    except ValueError as e:
        raise LicenseError("chave publica de licenca invalida") from e


def default_license_path() -> Path:
    from ..config import ROOT
    return ROOT / "data" / "roach-license.txt"


def load_license(path: str | os.PathLike | None = None,
                 token: str | None = None,
                 public_key_hex: str | None = None,
                 now: int | None = None) -> LicenseState:
    """Le e valida a licenca; nunca lanca por licenca invalida (cai no free)."""
    now = int(time.time()) if now is None else int(now)
    source = None
    raw = token
    if raw is None:
        env_tok = os.environ.get("ROACH_LICENSE", "").strip()
        if env_tok:
            raw = env_tok
            source = "env:ROACH_LICENSE"
        else:
            p = Path(path) if path else (Path(os.environ["ROACH_LICENSE_PATH"])
                                         if os.environ.get("ROACH_LICENSE_PATH")
                                         else default_license_path())
            source = str(p)
            try:
                if p.is_file():
                    raw = p.read_text(encoding="utf-8").strip()
            except OSError:
                raw = None
    if not raw:
        return _free_state("sem licenca (plano gratuito)", source=source)

    try:
        payload, body, sig = _parse_token(raw)
        pub = _public_key_bytes(public_key_hex)
        if not ed25519_verify(pub, body, sig):
            return _free_state("assinatura da licenca invalida", source=source)
        expired = validate_license_payload(payload, now=now)
    except LicenseError as e:
        return _free_state(f"licenca invalida: {e}", source=source)

    lid = payload.get("id")
    tenant = payload.get("tenant")
    plan = payload.get("plan")
    exp = payload.get("exp")
    if expired:
        when = time.strftime("%Y-%m-%d", time.gmtime(exp)) if exp else "?"
        return _free_state(f"licenca expirada em {when} (plano {plan}) — usando o gratuito",
                           tenant=tenant, license_id=lid, expires_at=exp, source=source)
    spec = PLANS[plan]
    limits = payload.get("limits") or {}
    daily_limit = 0  # plano pago: ilimitado por padrao
    if "daily_requests" in limits:
        daily_limit = int(limits["daily_requests"])
    return LicenseState(
        active=True, plan=plan, tenant=tenant, license_id=lid,
        expires_at=exp,
        reason="licenca valida",
        source=source,
        server_allowed=bool(spec["server"]),
        support_24h=bool(spec["support_24h"]),
        daily_limit=daily_limit,
    )


def install_license(token: str, path: str | os.PathLike | None = None,
                    public_key_hex: str | None = None,
                    now: int | None = None) -> Path:
    """Valida o token com a chave de producao e grava em data/roach-license.txt."""
    state = load_license(token=token, public_key_hex=public_key_hex, now=now)
    if not state.active:
        raise LicenseError(f"licenca rejeitada: {state.reason}")
    dst = Path(path) if path else default_license_path()
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    tmp.write_text(token.strip() + "\n", encoding="utf-8")
    os.replace(tmp, dst)
    return dst


def format_status(state: LicenseState) -> str:
    if state.active:
        exp = "sem expiracao"
        if state.expires_at:
            exp = "expira em " + time.strftime("%Y-%m-%d", time.gmtime(state.expires_at))
        daily = "ilimitado" if state.daily_limit == 0 else f"{state.daily_limit}/dia"
        return (f"Licenca ATIVA: plano={state.plan} ({state.plan_label}) "
                f"tenant={state.tenant} id={state.license_id} {exp} "
                f"pedidos={daily} servidor={'sim' if state.server_allowed else 'nao'} "
                f"suporte24h={'sim' if state.support_24h else 'nao'}")
    return (f"Licenca INATIVA (plano gratuito): {state.reason} "
            f"(limite {state.daily_limit or 'ilimitado'} pedidos/dia)")


def main(argv: list[str] | None = None) -> int:
    """CLI de licenca: --show [--path], --install <token|arquivo> [--path]."""
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="roach-license",
                                 description="Licenca offline do Roach")
    ap.add_argument("--show", action="store_true", help="mostra o estado da licenca")
    ap.add_argument("--install", metavar="TOKEN_OU_ARQUIVO",
                    help="valida e instala a licenca em data/roach-license.txt")
    ap.add_argument("--path", default=None, help="caminho do arquivo de licenca")
    args = ap.parse_args(argv)
    if args.install:
        raw = args.install.strip()
        p = Path(raw)
        if p.is_file():
            raw = p.read_text(encoding="utf-8").strip()
        try:
            dst = install_license(raw, path=args.path)
        except LicenseError as e:
            print(f"[roach-license] {e}", file=sys.stderr)
            return 2
        print(f"[roach-license] instalada em {dst}")
        print(format_status(load_license(path=args.path)))
        return 0
    if args.show or not args.install:
        state = load_license(path=args.path)
        print(format_status(state))
        return 0 if state.active else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
