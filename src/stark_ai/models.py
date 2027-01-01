"""Registro de modelos GGUF: tiers compactos p/ rodar simultaneo e barato.

vram_gb = estimativa do modelo Q4_K_M + KV cache em ctx padrao.
Apos o download medimos o tamanho real do arquivo (file_size) na CLI.
Modelos externos podem ser registrados em tempo de execucao com
register_external() (SDK do Roach) — nunca sobrescreve um id nativo.
"""
from dataclasses import dataclass
from pathlib import Path

from .config import MODELS_DIR


@dataclass(frozen=True)
class ModelSpec:
    id: str
    file: str
    role: str
    vram_gb: float
    default_ctx: int = 8192
    family: str = ""          # p/ speculative decoding (draft da mesma familia)
    external_path: str = ""   # caminho absoluto de GGUF registrado em runtime (SDK)

    @property
    def path(self) -> Path:
        return Path(self.external_path) if self.external_path else MODELS_DIR / self.file

    def downloaded(self) -> bool:
        return self.path.exists()


# --- Frota v0.1 (Q4_K_M: melhor relacao qualidade/byte p/ uso local) ---
CODER_7B = ModelSpec("coder-7b", "qwen2.5-coder-7b-instruct-q4_k_m.gguf",
                     "codigo: gerar/refatorar/debugar", 5.3, 8192, "qwen2.5")
GENERAL_4B = ModelSpec("general-4b", "Qwen3-4B-Q4_K_M.gguf",
                       "geral/raciocinio: conversa, pesquisa, analise", 2.9, 8192, "qwen3")
QWEN3_1_7B = ModelSpec("qwen3-1.7b", "Qwen3-1.7B-Q4_K_M.gguf",
                       "lite: chatbot diario, alta capacidade/byte", 1.9, 8192, "qwen3")
QWEN3_30B_A3B = ModelSpec("qwen3-30b-a3b", "Qwen3-30B-A3B-Q4_K_M.gguf",
                          "MoE 30B (3B ativos): qualidade de gigante via pinagem de experts",
                          17.3, 8192, "qwen3")
CYBERCODER_3B = ModelSpec("cybercoder-3b", "Stark-CyberCoder-3B-cc1v2-Q4_K_M.gguf",
                          "cyberseguranca defensiva EXPERIMENTAL CyberCoder-1 (cc1-v2 ckpt62, principal desde 30/12/2026 por decisao do Augusto): normalizada conceito 9/14 vs base 11/14, v3 16/43 vs 14/43, holdout cyber 7/14 vs 6/14, holdout codigo 17/20 (empate base)",
                          2.4, 8192, "qwen2.5")
ONOR_1 = ModelSpec("onor-1", "Stark-Onor-1-3B-Q4_K_M.gguf",
                   "familia Onor (principal em investimento) EXPERIMENTAL onor-1: QLoRA cc1-v2 preparado 414 treino/73 holdout, job-d949286a 104 passos (loss final 0,79), checkpoints 26/52/78/104; gates de conceito/holdout vs cc1-v2 pendentes — sem alegacao de superioridade medida",
                   2.4, 8192, "qwen2.5")
CYBERCODER_3B_V7 = ModelSpec("cybercoder-3b-v7", "Stark-CyberCoder-3B-v7-Q4_K_M.gguf",
                             "cyberseguranca defensiva EXPERIMENTAL em testes v7 ckpt12: rubrica antiga conceito 10/14, v3 13/43 vs 17/43; normalizada conceito 8/14 vs base 11/14, v3 14/43, holdout 5/14 vs 6/14",
                             2.4, 8192, "qwen2.5")
STARK_CODER_V8 = ModelSpec("stark-coder-v8", "Stark-Coder-v8-Q4_K_M.gguf",
                           "codigo geral multilinguagem EXPERIMENTAL v8 ckpt12: eval geral 11/20 vs base 12/20 (inclui Rattle)",
                           2.4, 8192, "qwen2.5")
STARK_D2D_1 = ModelSpec("stark-d2d-1", "Stark-D2D-1-Q4_K_M.gguf",
                        "dia a dia EXPERIMENTAL D2D-1: dia 13/20 vs base 12/20, humano 1/8, geral 14/20",
                        2.4, 8192, "qwen2.5")
STARK_D2D_MOBILE_1 = ModelSpec("stark-d2d-mobile-1", "Stark-D2D-1-Mobile-Q4_K_M.gguf",
                               "dia a dia mobile EXPERIMENTAL D2D Mobile 1.5B: dia 11/20 vs base15 9/20 (contaminado), humano 0/8",
                               1.6, 4096, "qwen2.5")
FAST_1_5B = ModelSpec("fast-1.5b", "qwen2.5-1.5b-instruct-q4_k_m.gguf",
                      "rapido/roteador: respostas curtas, maquinas antigas", 1.4, 4096, "qwen2.5")
EMBED = ModelSpec("embed", "nomic-embed-text-v1.5.Q4_K_M.gguf",
                  "embeddings p/ busca/RAG local", 0.3, 8192, "nomic")

REGISTRY: dict[str, ModelSpec] = {m.id: m for m in (CODER_7B, GENERAL_4B, QWEN3_1_7B, CYBERCODER_3B, CYBERCODER_3B_V7, ONOR_1, STARK_CODER_V8, STARK_D2D_1, STARK_D2D_MOBILE_1, QWEN3_30B_A3B, FAST_1_5B, EMBED)}

# Speculative decoding: draft 1.5B (mesmo vocab Qwen2.5) acelera o Coder-7B.
DRAFT_FOR: dict[str, str] = {"coder-7b": "fast-1.5b"}


def get(model_id: str) -> ModelSpec:
    try:
        return REGISTRY[model_id]
    except KeyError:
        raise SystemExit(f"Modelo desconhecido: {model_id}. Opcoes: {', '.join(REGISTRY)}")


_EXTERNAL: set[str] = set()


def register_external(model_id: str, path, vram_gb: float, family: str = "",
                      role: str = "", ctx: int = 8192) -> ModelSpec:
    """Registra um GGUF externo por caminho absoluto; nao sobrescreve id nativo."""
    from pathlib import Path as _P

    import os as _os
    import re as _re

    if not _re.fullmatch(r"[a-z0-9][a-z0-9_-]{1,63}", model_id or ""):
        raise ValueError(f"id de modelo invalido (1-64, a-z0-9_-): {model_id!r}")
    p = _P(path)
    if not p.is_absolute():
        raise ValueError(f"caminho do modelo deve ser absoluto: {path!r}")
    if p.suffix.lower() != ".gguf":
        raise ValueError(f"arquivo nao e GGUF: {path!r}")
    if not p.is_file():
        raise ValueError(f"arquivo GGUF nao encontrado: {path!r}")
    allowed_root = _os.environ.get("ROACH_MODEL_ROOTS", "")
    if allowed_root:
        rp = p.resolve()
        roots = [x.strip() for x in allowed_root.split(";") if x.strip()]
        if not any(rp == r or str(rp).startswith(str(_P(r).resolve()) + _os.sep)
                   for r in roots):
            raise ValueError(f"caminho fora das raizes permitidas (ROACH_MODEL_ROOTS): {path!r}")
    if not (0.1 <= float(vram_gb) <= 128.0):
        raise ValueError(f"vram_gb fora da faixa valida (0.1..128): {vram_gb!r}")
    if not (512 <= int(ctx) <= 131072):
        raise ValueError(f"ctx fora da faixa valida (512..131072): {ctx!r}")
    if model_id in REGISTRY and model_id not in _EXTERNAL:
        raise ValueError(f"id nativo nao pode ser sobrescrito: {model_id!r}")
    spec = ModelSpec(model_id, p.name, role or f"externo: {p.name}",
                     float(vram_gb), int(ctx), family, external_path=str(p))
    REGISTRY[model_id] = spec
    _EXTERNAL.add(model_id)
    return spec


def fits_budget(model_ids: list[str], budget_gb: float) -> tuple[bool, float]:
    """True se a soma dos modelos cabe no orcamento (VRAM ou RAM)."""
    total = sum(REGISTRY[m].vram_gb for m in model_ids)
    return total <= budget_gb, round(total, 2)
