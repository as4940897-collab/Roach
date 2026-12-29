"""Leitor minimo de metadados GGUF (stdlib): o DNA do modelo, sem carregar pesos.

Permite ao Roach decidir offload parcial (camadas), contexto e cache pelo
tamanho real da arquitetura — essencial p/ rodar modelo pesado em maquina fraca.
Formato: magic 'GGUF', versao u32, contagens u64, pares chave/valor tipados.
"""
import struct
from pathlib import Path

_FIXED = {0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2), 4: ("<I", 4),
          5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1), 10: ("<Q", 8), 11: ("<q", 8),
          12: ("<d", 8)}


def _read_str(f) -> str:
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf-8", "replace")


def _read_value(f, vtype: int):
    if vtype in _FIXED:
        fmt, size = _FIXED[vtype]
        return struct.unpack(fmt, f.read(size))[0]
    if vtype == 8:  # STRING
        return _read_str(f)
    if vtype == 9:  # ARRAY
        (etype,) = struct.unpack("<I", f.read(4))
        (alen,) = struct.unpack("<Q", f.read(8))
        if etype == 8:
            return [_read_str(f) for _ in range(alen)]
        if etype in _FIXED:
            fmt, size = _FIXED[etype]
            return [struct.unpack(fmt, f.read(size))[0] for _ in range(alen)]
        raise ValueError(f"tipo de array GGUF desconhecido: {etype}")
    raise ValueError(f"tipo GGUF desconhecido: {vtype}")


def read_metadata(path: str | Path) -> dict:
    """Metadados escalares/texto do GGUF (arquitetura, bloco_count, contexto...)."""
    meta: dict = {}
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            raise ValueError(f"nao e' GGUF: {path}")
        f.read(4)  # versao
        f.read(8)  # tensor_count (nao precisamos)
        (kv_count,) = struct.unpack("<Q", f.read(8))
        for _ in range(kv_count):
            key = _read_str(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_value(f, vtype)
            if isinstance(val, (int, float, str, bool)):
                meta[key] = val
    return meta


def _find(meta: dict, suffix: str):
    for k, v in meta.items():
        if k.endswith(suffix):
            return v
    return None


def block_count(meta: dict) -> int | None:
    v = _find(meta, ".block_count")
    return int(v) if v is not None else None


def context_length(meta: dict) -> int | None:
    v = _find(meta, ".context_length")
    return int(v) if v is not None else None


def expert_count(meta: dict) -> int | None:
    """Nº de experts por camada (modelos MoE); None se denso/desconhecido."""
    v = _find(meta, ".expert_count")
    return int(v) if v is not None else None


def is_moe(meta: dict) -> bool:
    arch = str(meta.get("general.architecture", "")).lower()
    n = expert_count(meta)
    return bool((n and n > 1) or "moe" in arch or "deepseek" in arch)
