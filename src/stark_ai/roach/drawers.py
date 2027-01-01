"""Gavetas neurais do Roach: conteudo compactado, aberto so quando necessario.

O e-token comprime o contexto em voo para economizar tokens; o trecho
omitido nao precisa se perder: a gaveta guarda o original compactado com
zlib (nivel 9) em data/roach_drawers/, endereçado pelo SHA256 do conteudo
(dedup automatico), com um indice minimo (rotulo, tags, palavras-chave,
tamanhos). O modelo/operador ve apenas a referencia curta
(`gaveta:<id>`); o texto completo so volta ao contexto quando alguem abre
a gaveta explicitamente (DRAWER open) ou quando a busca (DRAWER search)
encontra o assunto.

100% local, stdlib: nenhum conteudo sai da maquina. E' o "disco" da
memoria de trabalho do Roach: leve em RAM/contexto, recuperavel sob demanda.

Uso:
    python -m stark_ai.roach.drawers put <arquivo> [--label X --tags a,b]
    python -m stark_ai.roach.drawers search <termos>
    python -m stark_ai.roach.drawers open <id>
    python -m stark_ai.roach.drawers list
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import zlib
from collections import Counter
from datetime import date
from pathlib import Path

_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9_]{2,}")
_STOP = {
    "para", "com", "que", "uma", "uns", "umas", "dos", "das", "nos", "nas",
    "por", "pelo", "pela", "isso", "este", "esta", "esse", "essa", "como",
    "mais", "muito", "sobre", "entre", "sem", "seu", "sua", "meu", "minha",
    "the", "and", "for", "with", "this", "that", "from",
}
MAX_DRAWER_CHARS = 8_000_000


class DrawerError(ValueError):
    """Gaveta/consulta invalida (mensagem legivel, PT-BR)."""


def _keywords(text: str, n: int = 40) -> list[str]:
    words = [w.lower() for w in _WORD_RE.findall(text) if w.lower() not in _STOP]
    return [w for w, _c in Counter(words).most_common(n)]


class DrawerStore:
    """Store de gavetas: arquivos .zlib + index.json, dedup por SHA256."""

    def __init__(self, root: str | os.PathLike | None = None):
        if root is None:
            from ..config import ROOT
            root = ROOT / "data" / "roach_drawers"
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self._index_path = self.root / "index.json"
        self._lock = threading.Lock()
        self._index: dict[str, dict] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self._index_path.is_file():
                raw = json.loads(self._index_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._index = raw
        except Exception:
            self._index = {}

    def _save(self) -> None:
        tmp = self._index_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(self._index, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self._index_path)

    def _path(self, drawer_id: str) -> Path:
        return self.root / f"{drawer_id}.zlib"

    def put(self, content: str, label: str = "", tags: list | None = None) -> dict:
        """Guarda o conteudo compactado; mesmo conteudo = mesma gaveta (dedup)."""
        text = str(content or "")
        if not text.strip():
            raise DrawerError("conteudo vazio: nada para guardar na gaveta")
        if len(text) > MAX_DRAWER_CHARS:
            raise DrawerError(f"conteudo grande demais (>{MAX_DRAWER_CHARS} chars)")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        drawer_id = f"drawer-{digest[:12]}"
        raw = text.encode("utf-8")
        packed = zlib.compress(raw, level=9)
        with self._lock:
            existed = drawer_id in self._index
            if not existed:
                self._path(drawer_id).write_bytes(packed)
                self._index[drawer_id] = {
                    "id": drawer_id, "label": str(label or text.splitlines()[0][:80]),
                    "tags": [str(t) for t in (tags or [])],
                    "keywords": _keywords(text),
                    "sha256": digest,
                    "chars": len(text), "bytes_raw": len(raw),
                    "bytes_packed": len(packed),
                    "saved_pct": round(100.0 * (1 - len(packed) / max(1, len(raw))), 1),
                    "created_at": date.today().isoformat(),
                }
                self._save()
            meta = dict(self._index[drawer_id])
        meta["deduplicated"] = existed
        return meta

    def _resolve(self, ref: str) -> str:
        ref = str(ref or "").strip().lower()
        if ref in self._index:
            return ref
        for did in self._index:
            if did.startswith(ref):
                return did
        raise DrawerError(f"gaveta nao encontrada: {ref!r}")

    def open(self, ref: str) -> dict:
        """Abre a gaveta: descompacta e devolve o conteudo completo."""
        drawer_id = self._resolve(ref)
        path = self._path(drawer_id)
        if not path.is_file():
            raise DrawerError(f"arquivo da gaveta ausente: {drawer_id}")
        content = zlib.decompress(path.read_bytes()).decode("utf-8")
        return {"id": drawer_id, "content": content, "meta": dict(self._index[drawer_id])}

    def search(self, query: str, limit: int = 5) -> list[dict]:
        """Busca por termos (rotulo/tags/palavras-chave); devolve SO referencias.

        Nao descompacta nada: quem decide abrir e' o chamador (open).
        """
        terms = [w.lower() for w in _WORD_RE.findall(str(query or ""))]
        if not terms:
            raise DrawerError("busca vazia: informe ao menos um termo")
        scored = []
        for meta in self._index.values():
            hay = " ".join([meta.get("label", ""), " ".join(meta.get("tags", [])),
                            " ".join(meta.get("keywords", []))]).lower()
            score = sum(1 for t in terms if t in hay)
            if score:
                scored.append({**{k: meta[k] for k in
                                  ("id", "label", "tags", "chars", "bytes_packed", "saved_pct")},
                               "score": score})
        scored.sort(key=lambda s: (-s["score"], s["id"]))
        return scored[:max(1, int(limit or 5))]

    def list(self) -> list[dict]:
        with self._lock:
            return sorted((dict(m) for m in self._index.values()),
                          key=lambda m: (m.get("created_at", ""), m["id"]))

    def stats(self) -> dict:
        items = list(self._index.values())
        raw = sum(m.get("bytes_raw", 0) for m in items)
        packed = sum(m.get("bytes_packed", 0) for m in items)
        return {"drawers": len(items), "bytes_raw": raw, "bytes_packed": packed,
                "saved_pct": round(100.0 * (1 - packed / max(1, raw)), 1) if items else 0.0,
                "root": str(self.root)}


def main(argv: list[str] | None = None) -> int:
    """CLI: put <arq> | open <id> | search <termos> | list"""
    import argparse
    import sys

    ap = argparse.ArgumentParser(prog="roach-drawers",
                                 description="Gavetas neurais do Roach (compacta local, abre sob demanda)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("put", help="guarda um arquivo de texto numa gaveta")
    pp.add_argument("file")
    pp.add_argument("--label", default="")
    pp.add_argument("--tags", default="")
    po = sub.add_parser("open", help="abre (descompacta) uma gaveta pelo id")
    po.add_argument("id")
    ps = sub.add_parser("search", help="busca gavetas por termos (so referencias)")
    ps.add_argument("query")
    sub.add_parser("list", help="lista as gavetas")
    args = ap.parse_args(argv)
    store = DrawerStore()
    try:
        if args.cmd == "put":
            text = Path(args.file).read_text(encoding="utf-8", errors="replace")
            meta = store.put(text, label=args.label,
                             tags=[t for t in args.tags.split(",") if t.strip()])
            print(json.dumps(meta, ensure_ascii=False, indent=2))
        elif args.cmd == "open":
            print(store.open(args.id)["content"])
        elif args.cmd == "search":
            print(json.dumps(store.search(args.query), ensure_ascii=False, indent=2))
        else:
            print(json.dumps({"stats": store.stats(), "drawers": store.list()},
                             ensure_ascii=False, indent=2))
        return 0
    except (DrawerError, OSError) as e:
        print(f"[roach-drawers] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
