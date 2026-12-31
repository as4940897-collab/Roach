"""Roach Guardian — auditoria estatica de seguranca p/ codigo gerado por IA.

Varre arquivos/pastas (texto) atras de padroes perigosos comuns e devolve
achados legiveis (regra, severidade, linha, trecho REDIGIDO). Segredos nunca
aparecem nos achados. Correcoes automaticas so nas mecanicas e seguras
(verify=False -> True, contexto SSL nao verificado -> padrao, debug=True ->
False); todo o resto e' manual por desenho — o Guardian aponta, o operador
(ou a IA de codigo, guiada pela skill `roach-guardian`) corrige.

Uso no nucleo: tipo GUARDIAN (admin no gateway). Uso direto:
    python -m stark_ai.roach.guardian <arquivo|pasta> [--apply]
"""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_FILE_BYTES = 512_000
MAX_FILES = 200
TEXT_EXTS = {
    ".py", ".pyw", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs",
    ".java", ".kt", ".scala", ".c", ".h", ".cpp", ".cc", ".hpp", ".cs",
    ".go", ".rb", ".php", ".sh", ".bash", ".ps1", ".pl", ".lua", ".swift",
    ".rs", ".yml", ".yaml", ".toml", ".ini", ".cfg", ".conf", ".env", ".json",
}
SKIP_DIRS = {".git", "__pycache__", "node_modules", ".venv", "venv", "dist",
             "build", ".tox", ".eggs", ".mypy_cache", ".pytest_cache"}


class GuardianError(ValueError):
    """Caminho invalido, extensao nao auditavel ou arquivo grande demais."""


@dataclass(frozen=True)
class Rule:
    id: str
    level: str  # crit | warn
    patterns: tuple[str, ...]
    message: str
    safe_fix: bool = False


RULES: tuple[Rule, ...] = (
    Rule("verify-false", "crit", (r"\bverify\s*=\s*False\b",),
         "TLS sem verificacao de certificado (verify=False): ativa verificacao e corrija a cadeia CA; nunca desligue a verificacao.", True),
    Rule("unverified-ssl", "crit", (r"_?create_unverified_context\s*\(",),
         "Contexto SSL que nao verifica certificado: use ssl.create_default_context().", True),
    Rule("hardcoded-secret", "crit",
         (r"(?i)\b(api[_-]?key|apikey|secret|password|passwd|pwd|token|access[_-]?key)\b\s*[:=]\s*[\"']([^\"'\n]{8,})[\"']",),
         "Segredo em texto claro no codigo: mova para variavel de ambiente/cofre e ROTACIONE o valor (ele pode estar no historico)."),
    Rule("known-token", "crit",
         (r"\bsk-[A-Za-z0-9_\-]{16,}\b", r"\bAKIA[0-9A-Z]{16}\b", r"\bgh[pousr]_[A-Za-z0-9]{20,}\b",
          r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
         "Token/chave com formato conhecido embutido: remova e rotacione imediatamente."),
    Rule("eval-exec", "crit", (r"\b(eval|exec)\s*\(",),
         "eval/exec sobre texto: usa parser seguro ou tabela de comandos explicita."),
    Rule("pickle-load", "crit", (r"\bpickle\.loads?\s*\(",),
         "pickle.loads executa codigo embutido no payload: use formato de dados (json/struct) com validacao."),
    Rule("os-system", "crit", (r"\bos\.system\s*\(",),
         "os.system monta comando de shell: use subprocess com lista de argumentos (sem shell) e entrada validada."),
    Rule("sql-injection", "crit",
         (r"\.(execute|executemany|query)\s*\(\s*f[\"']", r"\.(execute|executemany|query)\([^)\n]*\.format\s*\("),
         "SQL montado por formatacao de texto: use parametros ligados (?/%s) — nunca interpole entrada na consulta."),
    Rule("shell-true", "warn", (r"\bshell\s*=\s*True\b",),
         "shell=True interpreta a linha inteira: passe lista de argumentos e shell=False."),
    Rule("weak-hash", "warn", (r"\bhashlib\.(md5|sha1)\s*\(",),
         "hashlib.md5/sha1 e' fraco p/ seguranca: confirme que nao protege senha/token; p/ segredo use sha256+ ou bcrypt/argon2."),
    Rule("weak-random", "warn", (r"\brandom\.(random|randint|randrange|choice|shuffle)\s*\(",),
         "random.* nao e' criptografico: se gerar token/id de seguranca, use o modulo secrets."),
    Rule("debug-true", "warn", (r"\b(debug|DEBUG)(\s*=\s*)True\b",),
         "Modo debug ligado (reloader/inspector em prod): desligue fora de desenvolvimento local.", True),
    Rule("bind-all", "warn", (r"[\"']0\.0\.0\.0[\"']",),
         "Bind em 0.0.0.0 expoe o servico a rede inteira: confirme token/TLS ou restrinja ao loopback."),
    Rule("cors-wildcard", "warn",
         (r"Access-Control-Allow-Origin[\"']?\s*[:=]\s*[\"']\*", r"allow_origins\s*=\s*\[\s*[\"']\*"),
         "CORS com '*' aceita qualquer origem: restrinja as origens confiaveis."),
    Rule("yaml-unsafe-load", "warn", (r"\byaml\.load\s*\((?![^)\n]*SafeLoader)",),
         "yaml.load sem SafeLoader pode instanciar objetos arbitrarios: use yaml.safe_load."),
    Rule("mktemp", "warn", (r"\btempfile\.mktemp\s*\(",),
         "tempfile.mktemp foi removido do uso seguro (corrida TOCTOU): use mkstemp/NamedTemporaryFile."),
)

# Correcoes mecanicas reversiveis (somente estas sao aplicadas com --apply).
SAFE_FIXES: dict[str, tuple[str, str]] = {
    "verify-false": (r"\b(verify)(\s*=\s*)False\b", r"\1\2True"),
    "unverified-ssl": (r"_?create_unverified_context\b", "create_default_context"),
    "debug-true": (r"\b(debug|DEBUG)(\s*=\s*)True\b", r"\1\2False"),
}

# Redacao de trechos: nenhum segredo sai num achado.
_REDACT_SUBS: tuple[tuple[re.Pattern, str], ...] = (
    (re.compile(r"(?i)\b(api[_-]?key|apikey|secret|password|passwd|pwd|token|access[_-]?key)\b(\s*[:=]\s*[\"'])[^\"'\n]{4,}([\"'])"),
     r"\1\2***\3"),
    (re.compile(r"\bsk-[A-Za-z0-9_\-]{8,}"), "sk-***"),
    (re.compile(r"\bAKIA[0-9A-Z]{8,}"), "AKIA***"),
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{8,}"), "gh_***"),
    (re.compile(r"(?i)\bBearer\s+\S+"), "Bearer ***"),
)

_PLACEHOLDER_MARKERS = ("example", "placeholder", "sua-", "your-", "xxxx",
                        "dummy", "changeme", "<", "${", "seu-", "inserir")


def _redact(line: str) -> str:
    out = line.strip()
    for pat, repl in _REDACT_SUBS:
        out = pat.sub(repl, out)
    return out[:160]


def _is_placeholder(value: str) -> bool:
    v = value.strip().lower()
    if len(v) < 8 or len(set(v)) == 1:
        return True
    return any(m in v for m in _PLACEHOLDER_MARKERS)


_COMPILED: tuple[tuple[Rule, tuple[re.Pattern, ...]], ...] = tuple(
    (rule, tuple(re.compile(p) for p in rule.patterns)) for rule in RULES)


def audit_text(text: str, label: str = "-") -> list[dict]:
    """Audita um texto e devolve achados (sem aplicar correcao alguma)."""
    findings: list[dict] = []
    for lineno, line in enumerate(str(text).splitlines(), start=1):
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        for rule, pats in _COMPILED:
            for pat in pats:
                m = pat.search(line)
                if not m:
                    continue
                if rule.id == "hardcoded-secret":
                    value = m.group(2) if m.lastindex and m.lastindex >= 2 else ""
                    if _is_placeholder(value):
                        continue
                f: dict = {"rule": rule.id, "level": rule.level,
                           "file": label, "line": lineno,
                           "column": m.start() + 1, "message": rule.message,
                           "snippet": _redact(line),
                           "safe_fix": bool(rule.safe_fix and
                                             rule.id in SAFE_FIXES),
                           "fix": (SAFE_FIXES[rule.id][1].replace(r"\1\2", "")
                                   if rule.id in SAFE_FIXES else None)}
                if rule.id == "verify-false":
                    f["fix"] = "verify=True"
                elif rule.id == "unverified-ssl":
                    f["fix"] = "create_default_context()"
                elif rule.id == "debug-true":
                    f["fix"] = "debug=False"
                findings.append(f)
                break  # uma ocorrencia por regra/linha basta
    return findings


def apply_safe_fixes(text: str) -> tuple[str, int]:
    """Aplica somente correcoes mecanicas seguras; devolve (novo_texto, n).

    Linhas de comentario inteiro nao sao reescritas (mesma regra da
    auditoria): documentar o padrao perigoso num comentario nao conta.
    """
    total = 0
    out_lines = []
    for line in str(text).splitlines(keepends=True):
        if line.lstrip().startswith("#"):
            out_lines.append(line)
            continue
        new_line = line
        for _rule_id, (pat, repl) in SAFE_FIXES.items():
            new_line, n = re.subn(pat, repl, new_line)
            total += n
        out_lines.append(new_line)
    return "".join(out_lines), total


def _summary(findings: list[dict], files: int, fixed: int = 0) -> dict:
    return {
        "files_audited": files,
        "total": len(findings),
        "crit": sum(1 for f in findings if f["level"] == "crit"),
        "warn": sum(1 for f in findings if f["level"] == "warn"),
        "safe_fixes_available": sum(1 for f in findings if f.get("safe_fix")),
        "fixed": fixed,
    }


def _read_text(p: Path) -> str:
    if p.suffix.lower() not in TEXT_EXTS:
        raise GuardianError(
            f"extensao nao auditavel: {p.suffix or '(sem extensao)'} "
            f"({p.name}). Suportadas: {', '.join(sorted(TEXT_EXTS))}")
    if p.stat().st_size > MAX_FILE_BYTES:
        raise GuardianError(
            f"arquivo maior que {MAX_FILE_BYTES} bytes: {p.name}")
    return p.read_text(encoding="utf-8", errors="replace")


def audit_file(path: str | os.PathLike, apply_fixes: bool = False) -> dict:
    """Audita um arquivo; com apply_fixes, corrige apenas os itens seguros."""
    p = Path(path)
    if not p.is_file():
        raise GuardianError(f"arquivo nao encontrado: {p}")
    text = _read_text(p)
    fixed = 0
    if apply_fixes:
        new_text, fixed = apply_safe_fixes(text)
        if fixed:
            tmp = p.with_suffix(p.suffix + ".guardian-tmp")
            tmp.write_text(new_text, encoding="utf-8")
            os.replace(tmp, p)
            text = new_text
    findings = audit_text(text, label=str(p))
    return {"findings": findings, "summary": _summary(findings, 1, fixed)}


def _iter_files(root: Path) -> list[Path]:
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(d for d in dirnames
                             if d not in SKIP_DIRS and not d.startswith("."))
        for name in sorted(filenames):
            p = Path(dirpath) / name
            if p.suffix.lower() in TEXT_EXTS:
                out.append(p)
                if len(out) >= MAX_FILES:
                    return out
    return out


def audit_path(path: str | os.PathLike, apply_fixes: bool = False) -> dict:
    """Audita arquivo ou pasta inteira (sem seguir venv/node_modules/dist)."""
    p = Path(path)
    if not p.exists():
        raise GuardianError(f"caminho nao encontrado: {p}")
    if p.is_file():
        return audit_file(p, apply_fixes=apply_fixes)
    if not p.is_dir():
        raise GuardianError(f"caminho nao e' arquivo nem pasta: {p}")
    findings: list[dict] = []
    fixed_total = 0
    files = _iter_files(p)
    for fp in files:
        try:
            r = audit_file(fp, apply_fixes=apply_fixes)
        except (OSError, GuardianError):
            continue  # arquivo ilegivel/grande nao derruba a auditoria da pasta
        findings.extend(r["findings"])
        fixed_total += int(r["summary"]["fixed"])
    findings.sort(key=lambda f: (f["file"], f["line"], f["rule"]))
    return {"findings": findings,
            "summary": _summary(findings, len(files), fixed_total),
            "truncated": len(files) >= MAX_FILES}


def main(argv: list[str] | None = None) -> int:
    """CLI: python -m stark_ai.roach.guardian <arquivo|pasta> [--apply] [--json]"""
    import argparse
    import json as _json

    ap = argparse.ArgumentParser(prog="roach-guardian",
                                 description="Auditoria de seguranca do Roach Guardian")
    ap.add_argument("path", help="arquivo ou pasta de codigo a auditar")
    ap.add_argument("--apply", action="store_true",
                    help="aplica apenas as correcoes mecanicas seguras")
    ap.add_argument("--json", action="store_true", help="saida JSON completa")
    args = ap.parse_args(argv)
    try:
        result = audit_path(args.path, apply_fixes=bool(args.apply))
    except GuardianError as e:
        print(f"[roach-guardian] {e}", file=sys.stderr)
        return 2
    s = result["summary"]
    if args.json:
        print(_json.dumps(result, ensure_ascii=False, indent=2))
    else:
        for f in result["findings"]:
            print(f"{f['level'].upper():4} {f['file']}:{f['line']} "
                  f"[{f['rule']}] {f['message']}")
            print(f"     | {f['snippet']}")
        print(f"[roach-guardian] {s['files_audited']} arquivo(s), "
              f"{s['total']} achado(s): {s['crit']} critico(s), {s['warn']} warn; "
              f"correcoes seguras: {s['fixed']} aplicadas"
              + (f", {s['safe_fixes_available']} disponiveis (--apply)" if not args.apply else ""))
    return 1 if s["crit"] > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
