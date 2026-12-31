"""Runtime remoto: mesmo contrato falando com o gateway HTTP (braco nuvem)."""
from .client import RoachClient


class RemoteRuntime(RoachClient):
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 600.0):
        super().__init__(base_url=base_url, token=token, timeout=timeout)


def remote_runtime(base_url: str, token: str | None = None,
                   timeout: float = 600.0) -> RemoteRuntime:
    return RemoteRuntime(base_url, token=token, timeout=timeout)
