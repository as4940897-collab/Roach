"""Tipos e cliente base do SDK Roach (contrato identico nos dois transportes)."""
from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field


class RoachError(RuntimeError):
    """Erro do nucleo Roach ou do transporte (mensagem legivel, sem vazar stack)."""


@dataclass
class RoachConfig:
    """Configuracao validada do nucleo (mesmos limites do policy do Roach)."""

    etoken_enabled: bool = True
    etoken_shadow: bool = False
    etoken_input_budget_tokens: int | None = None
    etoken_keep_recent: int = 2
    eco_default: bool = False
    idle_ttl_s: float = 300.0

    def __post_init__(self) -> None:
        if self.etoken_input_budget_tokens is not None:
            if isinstance(self.etoken_input_budget_tokens, bool) or \
                    not isinstance(self.etoken_input_budget_tokens, int):
                raise TypeError("etoken_input_budget_tokens deve ser int")
            if not (256 <= self.etoken_input_budget_tokens <= 65536):
                raise ValueError("etoken_input_budget_tokens deve estar entre 256 e 65536")
        if isinstance(self.etoken_keep_recent, bool) or \
                not isinstance(self.etoken_keep_recent, int):
            raise TypeError("etoken_keep_recent deve ser int")
        if not (0 <= self.etoken_keep_recent <= 10):
            raise ValueError("etoken_keep_recent deve estar entre 0 e 10")
        if isinstance(self.idle_ttl_s, bool) or \
                not isinstance(self.idle_ttl_s, (int, float)):
            raise TypeError("idle_ttl_s deve ser numero")
        if not (0.0 <= float(self.idle_ttl_s) <= 86400.0):
            raise ValueError("idle_ttl_s deve estar entre 0 e 86400")

    def to_payload(self) -> dict:
        etoken: dict = {"enabled": bool(self.etoken_enabled),
                        "shadow": bool(self.etoken_shadow),
                        "keep_recent": int(self.etoken_keep_recent)}
        if self.etoken_input_budget_tokens is not None:
            etoken["input_budget_tokens"] = int(self.etoken_input_budget_tokens)
        return {"etoken": etoken, "eco_default": bool(self.eco_default),
                "idle_ttl_s": float(self.idle_ttl_s)}


@dataclass
class RoachResult:
    content: str
    model_id: str | None = None
    mode: str | None = None
    eco: bool = False
    etoken: dict = field(default_factory=dict)
    compacted: int = 0
    raw: dict = field(default_factory=dict)


def _decode(line: str) -> dict:
    msg = json.loads(line)
    if msg.get("v") != 1:
        raise RoachError(f"versao Roach nao suportada: {msg.get('v')!r} (esperado 1)")
    return msg


class RoachClient:
    """Cliente do nucleo Roach sobre HTTP (braco nuvem) ou transporte local injetado.

    Transporte local = qualquer objeto com `request(msg, on_token=None) -> payload`
    no envelope roach/1 (ex.: o RoachRuntime do motor Stark). Sem transporte,
    fala HTTP com o gateway `python -m stark_ai.roach.cloud`.
    """

    def __init__(self, base_url: str | None = None, token: str | None = None,
                 transport=None, timeout: float = 600.0, retries: int = 2,
                 retry_delay_s: float = 0.5):
        self.base_url = (base_url or "").rstrip("/")
        if self.base_url and token:
            u = urllib.parse.urlparse(self.base_url)
            loopback = (u.hostname or "") in ("127.0.0.1", "localhost", "::1")
            if u.scheme == "http" and not loopback:
                raise ValueError(
                    "token em claro fora do loopback: use https:// ou sirva o gateway "
                    "por tras de TLS")
        self.token = token
        self.transport = transport
        self.timeout = timeout
        self.retries = max(0, int(retries))
        self.retry_delay_s = max(0.0, float(retry_delay_s))
        self._next_id = 1
        self._conn: http.client.HTTPConnection | None = None
        self._conn_key: tuple[str, int, bool] | None = None

    # ---------------- internos ----------------
    def _msg(self, type_: str, payload: dict | None = None) -> dict:
        msg = {"v": 1, "id": self._next_id, "type": type_, "payload": payload or {}}
        self._next_id += 1
        return msg

    def _call(self, type_: str, payload: dict | None = None, on_token=None) -> dict:
        msg = self._msg(type_, payload)
        if self.transport is not None:
            try:
                return self.transport.request(msg, on_token)
            except RoachError:
                raise
            except Exception as e:
                raise RoachError(f"transporte local falhou: {e}") from e
        return self._http_call(msg, on_token)

    def _http_call(self, msg: dict, on_token=None) -> dict:
        if not self.base_url:
            raise RoachError("sem base_url e sem transporte local: "
                             "use remote_runtime(url) ou local_runtime(mc)")
        last_err: Exception | None = None
        for attempt in range(self.retries + 1):
            try:
                return self._http_once(msg, on_token)
            except RoachError as e:
                last_err = e
                if attempt >= self.retries or on_token is not None:
                    raise
                # 429 com Retry-After: espera o servidor; demais: backoff curto.
                delay = self._retry_hint(getattr(e, "_retry_after", None), attempt)
                if delay > 0:
                    time.sleep(min(delay, 10.0))
        raise last_err or RoachError("gateway Roach falhou")

    @staticmethod
    def _retry_hint(retry_after: str | None, attempt: int) -> float:
        if retry_after:
            try:
                return float(retry_after)
            except ValueError:
                pass
        return 0.5 * (2 ** attempt)

    def _http_once(self, msg: dict, on_token=None) -> dict:
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if on_token is not None:
            headers["Accept"] = "application/x-ndjson"
        req = urllib.request.Request(
            self.base_url + "/roach/1" + ("?stream=1" if on_token is not None else ""),
            data=json.dumps(msg, ensure_ascii=False).encode(),
            method="POST", headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            err = RoachError(f"gateway Roach HTTP {e.code}: {body[:200]}")
            if e.code == 429:
                err._retry_after = e.headers.get("Retry-After")  # type: ignore[attr-defined]
            raise err from e
        except Exception as e:
            raise RoachError(f"gateway Roach inalcancavel: {e}") from e
        with resp:
            if on_token is None:
                env = _decode(resp.read().decode("utf-8", "replace"))
                return self._unwrap(env)
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    env = _decode(line)
                except Exception:
                    continue
                if env["type"] == "TOKEN":
                    p = env.get("payload") or {}
                    on_token(p.get("text", ""), p.get("model_id"), p.get("kind", "content"))
                elif env["type"] == "RESPONSE":
                    return self._unwrap(env)
        raise RoachError("gateway Roach encerrou sem RESPONSE")

    @staticmethod
    def _unwrap(env: dict) -> dict:
        if env.get("type") == "TOKEN":
            raise RoachError("resposta inesperada (TOKEN sem stream)")
        if not env.get("ok"):
            raise RoachError((env.get("payload") or {}).get("error", "erro Roach"))
        return env.get("payload") or {}

    # ---------------- API publica ----------------
    def hello(self) -> dict:
        return self._call("HELLO")

    def status(self) -> dict:
        return self._call("STATUS")

    def configure(self, config: RoachConfig | None = None, **kwargs) -> dict:
        cfg = config or RoachConfig(**kwargs)
        return self._call("CONFIG", cfg.to_payload())

    def register_model(self, model_id: str, path: str, vram_gb: float,
                       family: str = "", role: str = "", ctx: int = 8192) -> dict:
        """Registra qualquer GGUF por caminho; devolve o que o nucleo aceitou/rejeitou."""
        out = self._call("CONFIG", {"register_models": [{
            "id": model_id, "path": path, "vram_gb": float(vram_gb),
            "family": family, "role": role, "ctx": int(ctx)}]})
        return {"registered": out.get("registered_models") or [],
                "rejected": out.get("rejected_models") or []}

    def warm(self, model_id: str | None = None, text: str | None = None) -> dict:
        return self._call("WARM", {"model_id": model_id, "text": text})

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._call("EMBED", {"texts": list(texts)})["vectors"]

    def infer(self, prompt: str | None = None, messages: list[dict] | None = None,
              model_id: str | None = None, max_tokens: int = 1024,
              temperature: float = 0.7, think: bool | None = None,
              eco: bool | None = None, on_token=None) -> RoachResult:
        payload: dict = {"model_id": model_id, "max_tokens": int(max_tokens),
                         "temperature": float(temperature), "think": think, "eco": eco}
        if messages is not None:
            payload["messages"] = messages
        if prompt is not None:
            payload["prompt"] = prompt
        out = self._call("INFER", payload, on_token)
        return RoachResult(content=str(out.get("content", "")),
                           model_id=out.get("model_id"), mode=out.get("mode"),
                           eco=bool(out.get("eco")), etoken=dict(out.get("etoken") or {}),
                           compacted=int(out.get("compacted") or 0), raw=out)

    def diagnose(self, repair: bool = False) -> dict:
        return self._call("DIAGNOSE", {"repair": bool(repair)})

    def trainer(self, payload: dict) -> dict:
        """Braco treinador do Roach (admin no gateway): validate/plan/create_job/list_jobs/run_job."""
        return self._call("TRAIN", payload)

    def sentinel(self, payload: dict) -> dict:
        """CyberCoder Enterprise (admin): analyze/list_incidents/get_incident/set_status sobre logs do cliente."""
        return self._call("SENTINEL", payload)

    def drawer(self, payload: dict) -> dict:
        """Gavetas neurais do Roach (admin): put/open/search/list/stats — compactado local, abre sob demanda."""
        return self._call("DRAWER", payload)

    def guardian_audit(self, path: str, apply_fixes: bool = False) -> dict:
        """Roach Guardian: audita codigo (arquivo/pasta) por falhas de seguranca.

        No gateway remoto exige chave de **admin**. Sem `apply_fixes` apenas
        reporta achados (trechos redigidos, sem o segredo); com ele, aplica
        somente correcoes mecanicas seguras (verify=False, SSL nao
        verificado, debug=True) — o resto exige correcao manual.
        """
        return self._call("GUARDIAN", {"path": str(path),
                                       "apply_fixes": bool(apply_fixes)})

    def shutdown(self) -> dict:
        return self._call("SHUTDOWN")

    def close(self) -> None:
        close = getattr(self.transport, "close", None)
        if close:
            close()

    def __enter__(self) -> "RoachClient":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
