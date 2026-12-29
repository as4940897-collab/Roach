"""Gerenciador do llama-server: sobe 1 modelo por porta, conversa via API
compativel com OpenAI (/v1/chat/completions), desliga ao sair.

Simultaneidade economica: cada instancia e um processo separado regido pelo
orcamento de VRAM/RAM (models.fits_budget). Speculative decoding opcional:
draft 1.5B + target 7B na MESMA instancia (--spec-draft-model).
"""
import json
import subprocess
import time
import urllib.error
import urllib.request
from pathlib import Path

from . import config
from .models import ModelSpec


def build_command(spec: ModelSpec, port: int, ctx: int | None = None,
                  ngl: int | str = 99, threads: int | None = None,
                  draft: ModelSpec | None = None,
                  prefer_cuda: bool = True, embedding: bool = False,
                  flash_attn: str | None = None, cache_k: str | None = None,
                  cache_v: str | None = None, spec_type: str | None = None,
                  parallel: int | None = None, draft_n_max: int = 3,
                  draft_ngl: int | None = None,
                  n_cpu_moe: int | None = None, moe_cache_mib: int | None = None) -> list[str]:
    """Monta o comando do llama-server (funcao pura, testavel sem subir nada).

    Compactacao de inferencia (perfil Lite): flash_attn economiza VRAM de
    atencao; cache_k/v quantizam o KV cache (q8_0 = metade do f16);
    spec_type='ngram-simple' acelera sem modelo draft extra.
    """
    exe = config.llama_server_exe(prefer_cuda)
    cmd = [str(exe), "-m", str(spec.path),
           "--host", "127.0.0.1", "--port", str(port),
           "-c", str(ctx or spec.default_ctx),
           "-b", "2048", "-ub", "2048",
           "-ngl", str(ngl), "--jinja"]
    if flash_attn:
        cmd += ["--flash-attn", flash_attn]
    if cache_k:
        cmd += ["-ctk", cache_k]
    if cache_v:
        cmd += ["-ctv", cache_v]
    if spec_type:
        cmd += ["--spec-type", spec_type]
    if parallel:
        cmd += ["-np", str(parallel)]
    if n_cpu_moe:
        cmd += ["-ncmoe", str(n_cpu_moe)]
    if moe_cache_mib:
        cmd += ["--moe-cache-mib", str(moe_cache_mib)]
    if embedding:
        cmd += ["--embedding"]
    if threads:
        cmd += ["-t", str(threads)]
    if draft is not None:
        cmd += ["--spec-draft-model", str(draft.path),
                "--spec-draft-n-max", str(draft_n_max), "--draft-p-min", "0.75"]
        if draft_ngl is not None:
            cmd += ["-ngld", str(draft_ngl)]
    return cmd


def parse_sse_delta(line: str) -> tuple[str | None, str | None]:
    """(tipo, texto) de uma linha SSE: tipo 'content' ou 'reasoning'; (None,None) p/ resto."""
    line = line.strip()
    if not line.startswith("data:"):
        return None, None
    payload = line[5:].strip()
    if payload == "[DONE]":
        return None, None
    try:
        delta = json.loads(payload)["choices"][0]["delta"]
    except (ValueError, KeyError, IndexError, TypeError):
        return None, None
    if delta.get("reasoning_content"):
        return "reasoning", delta["reasoning_content"]
    if delta.get("content"):
        return "content", delta["content"]
    return None, None


def parse_sse_line(line: str) -> str | None:
    """Extrai delta.content de uma linha SSE; None p/ [DONE]/reasoning/outras."""
    kind, piece = parse_sse_delta(line)
    return piece if kind == "content" else None


class LlamaServer:
    def __init__(self, spec: ModelSpec, port: int = 11435, ctx: int | None = None,
                 ngl: int | str = 99, threads: int | None = None,
                 draft: ModelSpec | None = None, prefer_cuda: bool = True,
                 embedding: bool = False, flash_attn: str | None = None,
                 cache_k: str | None = None, cache_v: str | None = None,
                 spec_type: str | None = None, parallel: int | None = None,
                 draft_n_max: int = 3, draft_ngl: int | None = None,
                 n_cpu_moe: int | None = None, moe_cache_mib: int | None = None):
        self.spec = spec
        self.port = port
        self.cmd = build_command(spec, port, ctx, ngl, threads, draft, prefer_cuda,
                                 embedding, flash_attn, cache_k, cache_v,
                                 spec_type, parallel, draft_n_max, draft_ngl,
                                 n_cpu_moe, moe_cache_mib)
        self.proc: subprocess.Popen | None = None
        self.base = f"http://127.0.0.1:{port}"

    # ---------------- ciclo de vida ----------------
    def start(self, wait_s: int = 180) -> None:
        if not self.spec.path.exists():
            raise FileNotFoundError(f"Modelo nao baixado: {self.spec.path}")
        config.LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = config.LOGS_DIR / f"server-{self.spec.id}-{self.port}.log"
        # with: o filho herda o handle e o pai fecha o dele logo apos o spawn.
        with open(log_path, "ab") as log:
            self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT,
                                         cwd=str(config.ROOT))
        deadline = time.time() + wait_s
        while time.time() < deadline:
            rc = self.proc.poll()
            if rc is not None:
                self.proc = None
                hint = ""
                if rc in (3221225794, -1073741502):  # 0xC0000142 STATUS_DLL_INIT_FAILED
                    hint = " — sem memoria livre (VRAM/RAM) ou DLL nao inicializou"
                raise RuntimeError(f"llama-server encerrou (codigo {rc}){hint}. "
                                   f"Log: {log_path}")
            try:
                with urllib.request.urlopen(f"{self.base}/health", timeout=3) as r:
                    if r.status == 200:
                        return
            except Exception:
                time.sleep(1.5)
        self.stop()
        raise TimeoutError(f"Servidor nao ficou pronto em {wait_s}s. Log: {log_path}")

    def stop(self) -> None:
        proc, self.proc = self.proc, None
        if not proc or proc.poll() is not None:
            return
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)  # colhe o processo morto: sem zumbi/handle pendurado
            except subprocess.TimeoutExpired:
                pass

    def __enter__(self) -> "LlamaServer":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop()

    # ---------------- API ----------------
    def _post(self, path: str, payload: dict, timeout: int = 900) -> dict:
        req = urllib.request.Request(f"{self.base}{path}", method="POST",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read().decode())

    def chat(self, messages: list[dict], max_tokens: int = 1024,
             temperature: float = 0.7) -> str:
        data = self._post("/v1/chat/completions", {
            "model": self.spec.id, "messages": messages,
            "temperature": temperature, "max_tokens": max_tokens, "stream": False})
        return data["choices"][0]["message"]["content"]

    def chat_stream_events(self, messages: list[dict], max_tokens: int = 1024,
                           temperature: float = 0.7):
        """Streaming tipado: gera (kind, pedaco) com kind 'content'|'reasoning'."""
        payload = {"model": self.spec.id, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens, "stream": True}
        req = urllib.request.Request(f"{self.base}/v1/chat/completions", method="POST",
                                     data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=900) as resp:
            for raw in resp:
                line = raw.decode("utf-8", "ignore")
                if "[DONE]" in line:
                    break
                kind, piece = parse_sse_delta(line)
                if piece:
                    yield kind, piece

    def chat_stream(self, messages: list[dict], max_tokens: int = 1024,
                    temperature: float = 0.7):
        """Gera tokens em streaming (SSE do llama-server), um pedaco por vez."""
        for kind, piece in self.chat_stream_events(messages, max_tokens, temperature):
            if kind == "content":
                yield piece

    def embed(self, texts: list[str], batch: int = 16) -> list[list[float]]:
        """Embeddings em lotes pequenos (robusto p/ ctx/batch do servidor)."""
        out: list[list[float]] = []
        for i in range(0, len(texts), batch):
            piece = texts[i:i + batch]
            data = self._post("/v1/embeddings", {"model": self.spec.id, "input": piece})
            out += [d["embedding"] for d in sorted(data["data"], key=lambda d: d["index"])]
        return out
