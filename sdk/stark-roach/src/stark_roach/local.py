"""Runtime local: embrulha o nucleo Roach em-processo (sem HTTP, sem app)."""
from .client import RoachClient


class LocalRuntime(RoachClient):
    def __init__(self, core=None, transport=None):
        if transport is None:
            if core is None:
                from stark_ai.roach.core import RoachCore
                core = RoachCore()
            # Transporte minimo: entrega a mensagem direto ao nucleo.
            class _Direct:
                def __init__(self, c):
                    self.core = c

                def request(self, msg, on_token=None):
                    resp = self.core.handle(msg, emit_token=on_token)
                    if not resp.get("ok"):
                        from .client import RoachError
                        raise RoachError((resp.get("payload") or {}).get(
                            "error", "erro Roach (local)"))
                    return resp.get("payload") or {}

                def close(self):
                    pass

            transport = _Direct(core)
        super().__init__(transport=transport)
        self.core = core


def local_runtime(core=None) -> LocalRuntime:
    return LocalRuntime(core=core)
