"""Fachada publica do Roach: a API que o Stark usa p/ falar com a maquina.

Exemplo:
    with RoachRuntime() as rk:
        caps = rk.hello()
        out = rk.infer("explique juros compostos")          # roteia sozinho
        vecs = rk.embed(["ola"])
"""
import itertools
import threading

from . import protocol as P
from .core import RoachCore
from .notify import NotificationBus
from .transport import InProcessTransport


class RoachRuntime:
    def __init__(self, transport=None):
        # Sem transporte: nucleo em-processo (padrao leve). PipeTransport p/ isolamento.
        self.transport = transport or InProcessTransport(RoachCore())
        # Barramento de notificacoes: eventos do nucleo chegam por aqui (in-process ou pipe).
        self.notifications_bus = NotificationBus()
        core = getattr(self.transport, "core", None)
        if core is not None and hasattr(core, "set_notify_cb"):
            core.set_notify_cb(self.notifications_bus.publish)
        if hasattr(self.transport, "on_notify"):
            self.transport.on_notify = lambda p: self.notifications_bus.publish(
                p.get("level", "info"), p.get("source", "core"),
                p.get("title", ""), p.get("message", ""), p.get("data") or {})
        self._ids = itertools.count(1)
        self._lock = threading.Lock()

    def __enter__(self) -> "RoachRuntime":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def close(self) -> None:
        self.transport.close()

    def _call(self, type_: str, payload: dict | None = None, on_token=None) -> dict:
        with self._lock:
            msg_id = next(self._ids)
        return self.transport.request(P.make_msg(type_, msg_id, payload or {}), on_token)

    # ---------------- API ----------------
    def hello(self) -> dict:
        return self._call(P.HELLO)

    def status(self) -> dict:
        return self._call(P.STATUS)

    def configure_lite(self, opts_by_model: dict, port_base: int = 11435) -> dict:
        """Aplica o perfil Lite (ctx/flash/KV/spec por modelo) no nucleo."""
        payload = {"lite": opts_by_model, "port_base": port_base}
        out = self._call(P.CONFIG, payload)
        remember = getattr(self.transport, "remember_config", None)
        if remember:
            remember(payload)  # supervisor reaplica apos renascer o worker
        return out

    def set_eco_default(self, on: bool) -> dict:
        return self._call(P.CONFIG, {"eco_default": bool(on)})

    def configure_etoken(self, enabled: bool = True, input_budget_tokens: int | None = None,
                         keep_recent: int | None = None, shadow: bool | None = None) -> dict:
        """Braco e-token: comprime o contexto antes da inferencia (economia de tokens).

        shadow=True mede a economia sem alterar o trafego (piloto enterprise).
        """
        etoken: dict = {"enabled": bool(enabled)}
        if shadow is not None:
            etoken["shadow"] = bool(shadow)
        if input_budget_tokens is not None:
            etoken["input_budget_tokens"] = int(input_budget_tokens)
        if keep_recent is not None:
            etoken["keep_recent"] = int(keep_recent)
        return self._call(P.CONFIG, {"etoken": etoken})

    def reload_license(self) -> dict:
        """Recarrega o arquivo de licenca (apos instalar/renovar) sem reiniciar."""
        core = getattr(self.transport, "core", None)
        fn = getattr(core, "reload_license", None)
        if fn is None:
            return {}
        return fn()

    def set_web_enabled(self, on: bool, domains: list[str] | None = None) -> dict:
        return self._call(P.CONFIG, {"web_enabled": bool(on),
                                      "web_allowed_domains": domains})

    def web_search(self, query: str, consent: bool = False) -> dict:
        return self._call(P.WEB_SEARCH, {"query": query, "consent": consent})

    def notifications(self, since: int = 0, limit: int = 100) -> list[dict]:
        return self.notifications_bus.history(since, limit)

    def diagnose(self, repair: bool = False) -> dict:
        return self._call(P.DIAGNOSE, {"repair": repair})

    def trainer(self, payload: dict) -> dict:
        """Braco treinador: validate/plan/create_job/list_jobs/run_job (ver trainer.py)."""
        return self._call(P.TRAIN, payload)

    def sentinel(self, payload: dict) -> dict:
        """CyberCoder Enterprise: analisa logs do proprio cliente e recomenda contencao (ver sentinel.py)."""
        return self._call(P.SENTINEL, payload)

    def drawer(self, payload: dict) -> dict:
        """Gavetas neurais do Roach: put/open/search/list/stats (ver drawers.py)."""
        return self._call(P.DRAWER, payload)

    def guardian_audit(self, path: str, apply_fixes: bool = False) -> dict:
        """Roach Guardian: audita codigo a procura de falhas de seguranca.

        Sem apply_fixes apenas reporta; com ele, aplica somente correcoes
        mecanicas seguras (verify=False, SSL nao verificado, debug=True).
        Achados nunca expoem o segredo (trechos redigidos).
        """
        return self._call(P.GUARDIAN, {"path": str(path),
                                       "apply_fixes": bool(apply_fixes)})

    def supervisor_stats(self) -> dict:
        fn = getattr(self.transport, "stats", None)
        return fn() if fn else {"mode": "in-process", "supervised": False}

    def infer(self, prompt: str | None = None, messages: list[dict] | None = None,
              model_id: str | None = None, max_tokens: int = 1024,
              temperature: float = 0.7, think: bool | None = None, eco: bool | None = None,
              web: dict | None = None, on_token=None) -> dict:
        """Inferência completa; `on_token(texto, modelo, kind)` recebe o streaming."""
        payload = {"messages": messages, "model_id": model_id,
                   "max_tokens": max_tokens, "temperature": temperature, "think": think,
                   "eco": eco, "web": web}
        if prompt is not None:
            payload["prompt"] = prompt
        return self._call(P.INFER, payload, on_token=on_token)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return self._call(P.EMBED, {"texts": texts})["vectors"]

    def warm(self, model_id: str | None = None, text: str | None = None) -> dict:
        """Pre-aquece um modelo em background (previsto pelo texto digitado ou explicito)."""
        return self._call(P.WARM, {"model_id": model_id, "text": text})

    def shutdown(self) -> dict:
        return self._call(P.SHUTDOWN)
