"""Politica do Roach: validacao e limites do que entra no nucleo.

Regras duras (nunca afrouxar sem medir):
- CONFIG so aceita chaves conhecidas, modelos registrados e valores em faixa;
- pedidos generativos tem teto de tamanho (mensagens, textos, quantidades);
- cache/spec so dentro das listas que o llama.cpp realmente entende.
Entrada invalida vira ValueError legivel — nunca comando estranho no motor.
"""
import re

from ..models import REGISTRY

SPEC_TYPES = {"none", "draft-simple", "draft-eagle3", "draft-mtp", "draft-dflash",
              "draft-dspark", "draft-dflash2", "draft-lilicorr", "ngram-simple",
              "ngram-map-k", "ngram-map-k4v", "ngram-mod", "ngram-cache"}
CACHE_TYPES = {"f16", "bf16", "q8_0", "q4_0", "q4_1", "q5_0", "q5_1"}
FLASH_VALUES = {"on", "off", "auto"}
DEVICES = {"gpu", "cpu", "auto"}
_DOMAIN_RE = re.compile(r"^[a-z0-9][a-z0-9.-]*[a-z0-9]$")

MAX_MESSAGES = 200
MAX_CONTENT_CHARS = 32_000
MAX_EMBED_TEXTS = 128
MAX_EMBED_CHARS = 8_000


def _clamp_int(v, lo: int, hi: int) -> int | None:
    try:
        return max(lo, min(hi, int(v)))
    except (TypeError, ValueError):
        return None


def sanitize_lite_opts(opts: dict) -> dict:
    """Filtra/clampa as opcoes do perfil Lite de um modelo; descarta o desconhecido."""
    clean: dict = {}
    if opts.get("ctx") is not None:
        v = _clamp_int(opts["ctx"], 512, 32768)
        if v is not None:
            clean["ctx"] = v
    if opts.get("flash_attn") in FLASH_VALUES:
        clean["flash_attn"] = opts["flash_attn"]
    for key in ("cache_k", "cache_v"):
        if opts.get(key) in CACHE_TYPES:
            clean[key] = opts[key]
    if opts.get("spec_type") in SPEC_TYPES:
        clean["spec_type"] = opts["spec_type"]
    if opts.get("parallel") is not None:
        v = _clamp_int(opts["parallel"], 1, 8)
        if v is not None:
            clean["parallel"] = v
    if opts.get("device") in DEVICES:
        clean["device"] = opts["device"]
    if opts.get("threads") is not None:
        v = _clamp_int(opts["threads"], 1, 64)
        if v is not None:
            clean["threads"] = v
    return clean


def sanitize_config(payload: dict) -> dict:
    """CONFIG so com chaves conhecidas e modelos registrados; o resto e' descartado."""
    clean: dict = {}
    lite = payload.get("lite") or {}
    if isinstance(lite, dict):
        clean["lite"] = {mid: sanitize_lite_opts(o) for mid, o in lite.items()
                         if mid in REGISTRY and isinstance(o, dict)}
    if payload.get("port_base") is not None:
        v = _clamp_int(payload["port_base"], 1024, 65535)
        if v is not None:
            clean["port_base"] = v
    for key in ("eco_default", "web_enabled"):
        if key in payload:
            clean[key] = bool(payload[key])
    etoken = payload.get("etoken")
    if isinstance(etoken, dict):
        clean_etoken: dict = {}
        if "enabled" in etoken:
            clean_etoken["enabled"] = bool(etoken["enabled"])
        if etoken.get("input_budget_tokens") is not None:
            v = _clamp_int(etoken["input_budget_tokens"], 256, 65536)
            if v is not None:
                clean_etoken["input_budget_tokens"] = v
        if etoken.get("keep_recent") is not None:
            v = _clamp_int(etoken["keep_recent"], 0, 10)
            if v is not None:
                clean_etoken["keep_recent"] = v
        clean["etoken"] = clean_etoken
    if payload.get("idle_ttl_s") is not None:
        try:
            clean["idle_ttl_s"] = max(0.0, min(86400.0, float(payload["idle_ttl_s"])))
        except (TypeError, ValueError):
            pass
    registered = payload.get("register_models")
    if isinstance(registered, list):
        clean_models = []
        for item in registered[:8]:
            if not isinstance(item, dict):
                continue
            mid = str(item.get("id") or "")
            path = str(item.get("path") or "")
            if not mid or not path.lower().endswith(".gguf"):
                continue
            if mid in REGISTRY:
                # id nativo/existente nunca e sobrescrito pelo registro externo
                continue
            try:
                vram = float(item.get("vram_gb") or 2.0)
                ctx = int(item.get("ctx") or 8192)
            except (TypeError, ValueError):
                continue
            if not (0.1 <= vram <= 128.0) or not (512 <= ctx <= 131072):
                continue
            clean_models.append({
                "id": mid, "path": path, "vram_gb": vram,
                "family": str(item.get("family") or ""),
                "role": str(item.get("role") or ""), "ctx": ctx})
        clean["register_models"] = clean_models
    domains = payload.get("web_allowed_domains")
    if isinstance(domains, list):
        clean["web_allowed_domains"] = [
            d.lower() for d in domains if isinstance(d, str) and _DOMAIN_RE.match(d.lower())
        ][:20]
    return clean


def validate_infer(payload: dict) -> None:
    """Teto de tamanho e papéis validos — falha rapida e legivel (pt-BR)."""
    messages = payload.get("messages")
    if messages is not None:
        if not isinstance(messages, list) or len(messages) > MAX_MESSAGES:
            raise ValueError(f"messages invalido (max {MAX_MESSAGES} itens)")
        for m in messages:
            if not isinstance(m, dict) or m.get("role") not in ("system", "user", "assistant"):
                raise ValueError(f"papel de mensagem invalido: {m.get('role') if isinstance(m, dict) else type(m)}")
            if not isinstance(m.get("content", ""), str) or len(m.get("content", "")) > MAX_CONTENT_CHARS:
                raise ValueError(f"conteudo de mensagem excede {MAX_CONTENT_CHARS} caracteres")
    prompt = payload.get("prompt")
    if prompt is not None and (not isinstance(prompt, str) or len(prompt) > MAX_CONTENT_CHARS):
        raise ValueError(f"prompt excede {MAX_CONTENT_CHARS} caracteres")
    model_id = payload.get("model_id")
    if model_id is not None and model_id not in REGISTRY:
        raise ValueError(f"modelo nao registrado: {model_id}")
    max_tokens = payload.get("max_tokens")
    if max_tokens is not None:
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int):
            raise ValueError("max_tokens deve ser inteiro")
        if not 1 <= max_tokens <= 32768:
            raise ValueError("max_tokens fora da faixa 1..32768")
    temperature = payload.get("temperature")
    if temperature is not None:
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
            raise ValueError("temperature deve ser numerica")
        temperature = float(temperature)
        if temperature != temperature or temperature < 0 or temperature > 2:
            raise ValueError("temperature fora da faixa 0..2")


def validate_embed(payload: dict) -> None:
    texts = payload.get("texts") or []
    if not isinstance(texts, list) or len(texts) > MAX_EMBED_TEXTS:
        raise ValueError(f"texts invalido (max {MAX_EMBED_TEXTS} itens)")
    for t in texts:
        if not isinstance(t, str) or len(t) > MAX_EMBED_CHARS:
            raise ValueError(f"texto excede {MAX_EMBED_CHARS} caracteres")
