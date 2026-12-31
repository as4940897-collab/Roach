"""Canal de atualizacao versionado do Roach (manifesto assinado + rollback).

O manifesto e' um token assinado com Ed25519 (mesma custodia da licenca, com
dominio proprio `roach-release-v1`):

    STARKREL1.<payload_b64url>.<assinatura_b64url>

Payload JSON canonico: {"v":1,"version":"1.0.1","url":"https://...",
"sha256":"<64 hex>","notes":"..."}. O download do zip exige HTTPS (HTTP so
em loopback para testes locais), confere SHA-256 e troca a pasta de forma
atomica, guardando a versao anterior para rollback.

Uso:
    python -m stark_ai.roach.updater check --manifest <url|arquivo>
    python -m stark_ai.roach.updater apply --manifest <url|arquivo> --target <pasta>
    python -m stark_ai.roach.updater rollback --target <pasta>
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path

from . import licensing as L

_PREFIX = "STARKREL1"
_DOMAIN = b"roach-release-v1\n"
MAX_MANIFEST_BYTES = 64_000
MAX_ARCHIVE_BYTES = 300 * 1024 * 1024
MAX_EXTRACT_BYTES = 600 * 1024 * 1024
_VERSION_RE = re.compile(r"^\d+\.\d+\.\d+$")
_SHA_RE = re.compile(r"^[0-9a-f]{64}$")


class UpdateError(RuntimeError):
    """Manifesto invalido, download recusado ou falha na troca de versao."""


def _is_https_or_loopback(url: str) -> bool:
    try:
        u = urllib.parse.urlparse(url)
    except ValueError:
        return False
    if u.scheme == "https":
        return bool(u.hostname) and not u.username and not u.password
    if u.scheme == "http":
        return (u.hostname in ("127.0.0.1", "localhost", "::1")
                and not u.username and not u.password)
    return False


def sign_release_token(seed: bytes, version: str, url: str, sha256: str,
                       notes: str = "") -> str:
    payload = {"v": 1, "version": version, "url": url,
               "sha256": sha256.lower(), "notes": notes[:500]}
    _validate_payload(payload)
    body = L._canonical_payload(payload)
    sig = L.ed25519_sign(seed, _DOMAIN + body)
    return f"{_PREFIX}.{L._b64e(body)}.{L._b64e(sig)}"


def _validate_payload(payload: dict) -> None:
    if not isinstance(payload, dict) or payload.get("v") != 1:
        raise UpdateError("manifesto de release invalido (v)")
    if not isinstance(payload.get("version"), str) or \
            not _VERSION_RE.fullmatch(payload["version"]):
        raise UpdateError("versao de release invalida (use X.Y.Z)")
    if not isinstance(payload.get("url"), str) or \
            not _is_https_or_loopback(payload["url"]):
        raise UpdateError("url de release invalida (exige https)")
    if not isinstance(payload.get("sha256"), str) or \
            not _SHA_RE.fullmatch(payload["sha256"].lower()):
        raise UpdateError("sha256 de release invalido")
    notes = payload.get("notes", "")
    if not isinstance(notes, str) or len(notes) > 500:
        raise UpdateError("notes de release invalido")


def verify_release_token(token: str, public_key_hex: str | None = None) -> dict:
    raw = (token or "").strip()
    if raw.startswith("{"):
        try:
            raw = str(json.loads(raw).get("token", "")).strip()
        except Exception as e:
            raise UpdateError("manifesto malformado") from e
    parts = raw.split(".")
    if len(parts) != 3 or parts[0] != _PREFIX:
        raise UpdateError("formato de manifesto invalido (STARKREL1.payload.sig)")
    body = L._b64d(parts[1])
    sig = L._b64d(parts[2])
    pub = L._public_key_bytes(public_key_hex)
    if not L.ed25519_verify(pub, _DOMAIN + body, sig):
        raise UpdateError("assinatura do manifesto invalida")
    try:
        payload = json.loads(body.decode("utf-8"))
    except Exception as e:
        raise UpdateError("payload do manifesto ilegivel") from e
    _validate_payload(payload)
    return payload


def fetch_manifest(manifest_url: str, public_key_hex: str | None = None,
                   timeout: float = 15.0) -> dict:
    if manifest_url.startswith("/") or "://" not in manifest_url:
        p = Path(manifest_url)
        if p.stat().st_size > MAX_MANIFEST_BYTES:
            raise UpdateError("manifesto local grande demais")
        return verify_release_token(p.read_text(encoding="utf-8"),
                                    public_key_hex=public_key_hex)
    if not _is_https_or_loopback(manifest_url):
        raise UpdateError("manifesto exige https (ou http em loopback)")
    try:
        with urllib.request.urlopen(manifest_url, timeout=timeout) as r:
            raw = r.read(MAX_MANIFEST_BYTES + 1)
    except Exception as e:
        raise UpdateError(f"nao foi possivel baixar o manifesto: {e}") from e
    if len(raw) > MAX_MANIFEST_BYTES:
        raise UpdateError("manifesto grande demais")
    return verify_release_token(raw.decode("utf-8", "replace"),
                                public_key_hex=public_key_hex)


def _download(url: str, timeout: float = 60.0) -> bytes:
    if not _is_https_or_loopback(url):
        raise UpdateError("download de release exige https (ou http em loopback)")
    chunks: list[bytes] = []
    total = 0
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            while True:
                chunk = r.read(65536)
                if not chunk:
                    break
                total += len(chunk)
                if total > MAX_ARCHIVE_BYTES:
                    raise UpdateError("arquivo de release excede o limite")
                chunks.append(chunk)
    except UpdateError:
        raise
    except Exception as e:
        raise UpdateError(f"falha ao baixar a release: {e}") from e
    return b"".join(chunks)


def _safe_extract(zip_bytes: bytes, dest: Path) -> None:
    import io
    total = 0
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except Exception as e:
        raise UpdateError(f"zip de release invalido: {e}") from e
    with zf:
        for info in zf.infolist():
            name = info.filename.replace("\\", "/")
            if name.startswith("/") or ".." in Path(name).parts or \
                    re.match(r"^[A-Za-z]:", name):
                raise UpdateError(f"caminho inseguro no zip: {info.filename!r}")
            if (info.external_attr >> 16) & 0o170000 == 0o120000:
                raise UpdateError("zip contem link simbolico (recusado)")
            total += info.file_size
            if total > MAX_EXTRACT_BYTES:
                raise UpdateError("conteudo do zip excede o limite")
        zf.extractall(dest)


def _state_path(target: Path) -> Path:
    return target.parent / f".{target.name}.update-state.json"


def _read_state(target: Path) -> dict:
    p = _state_path(target)
    try:
        if p.is_file():
            data = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _write_state(target: Path, state: dict) -> None:
    p = _state_path(target)
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def apply_release(manifest: dict, zip_bytes: bytes, target_dir: str | os.PathLike,
                  keep_backup: bool = True) -> dict:
    """Verifica hash, extrai e troca a pasta de forma atomica; guarda backup."""
    body = bytes(zip_bytes)
    digest = hashlib.sha256(body).hexdigest()
    if digest != manifest.get("sha256", "").lower():
        raise UpdateError("sha256 do arquivo nao confere com o manifesto")
    target = Path(target_dir).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix=f".{target.name}.novo-", dir=target.parent))
    backup: Path | None = None
    try:
        _safe_extract(body, tmp)
        if not (tmp / "src" / "stark_ai" / "roach" / "cloud.py").is_file():
            raise UpdateError("pacote de release nao contem o runtime Roach esperado")
        state = _read_state(target)
        if target.exists():
            backup = target.parent / f".{target.name}.anterior-{int(time.time())}"
            os.replace(target, backup)
        try:
            os.replace(tmp, target)
        except Exception:
            if backup is not None and backup.exists() and not target.exists():
                os.replace(backup, target)
            raise
        state.update({"version": manifest["version"], "updated_at": int(time.time()),
                      "backup": backup.name if (backup is not None and keep_backup) else None,
                      "previous_version": state.get("version")})
        if backup is not None and not keep_backup:
            shutil.rmtree(backup, ignore_errors=True)
            backup = None
        _write_state(target, state)
        return {"ok": True, "version": manifest["version"], "target": str(target),
                "backup": str(backup) if backup is not None else None,
                "state": str(_state_path(target))}
    except UpdateError:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    except Exception as e:
        shutil.rmtree(tmp, ignore_errors=True)
        raise UpdateError(f"falha ao aplicar atualizacao: {e}") from e


def rollback_release(target_dir: str | os.PathLike) -> dict:
    target = Path(target_dir).resolve()
    state = _read_state(target)
    backup_name = state.get("backup")
    if not backup_name:
        raise UpdateError("nao ha versao anterior para rollback")
    backup = target.parent / backup_name
    if not backup.is_dir():
        raise UpdateError("backup do rollback nao encontrado")
    failed = target.parent / f".{target.name}.falhou-{int(time.time())}"
    try:
        if target.exists():
            os.replace(target, failed)
        os.replace(backup, target)
    except Exception as e:
        if failed.exists() and not target.exists():
            os.replace(failed, target)
        raise UpdateError(f"falha no rollback: {e}") from e
    shutil.rmtree(failed, ignore_errors=True)
    state.update({"backup": None, "rolled_back_at": int(time.time()),
                  "version": state.get("previous_version")})
    _write_state(target, state)
    return {"ok": True, "version": state.get("version"), "target": str(target)}


def apply_from_manifest(manifest_url: str, target_dir: str | os.PathLike,
                        public_key_hex: str | None = None,
                        timeout: float = 60.0) -> dict:
    manifest = fetch_manifest(manifest_url, public_key_hex=public_key_hex)
    data = _download(manifest["url"], timeout=timeout)
    return apply_release(manifest, data, target_dir)


def _cli(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="roach-updater",
                                 description="Atualizador verificado do Roach")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_check = sub.add_parser("check", help="baixa e verifica o manifesto")
    p_check.add_argument("--manifest", required=True)
    p_apply = sub.add_parser("apply", help="baixa, verifica e aplica a release")
    p_apply.add_argument("--manifest", required=True)
    p_apply.add_argument("--target", required=True)
    p_rb = sub.add_parser("rollback", help="volta para a versao anterior")
    p_rb.add_argument("--target", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            m = fetch_manifest(args.manifest)
            print(json.dumps(m, ensure_ascii=False, indent=2))
            return 0
        if args.cmd == "apply":
            out = apply_from_manifest(args.manifest, args.target)
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0
        out = rollback_release(args.target)
        print(json.dumps(out, ensure_ascii=False, indent=2))
        return 0
    except (UpdateError, L.LicenseError) as e:
        print(f"[roach-updater] {e}")
        return 2


if __name__ == "__main__":
    raise SystemExit(_cli())
