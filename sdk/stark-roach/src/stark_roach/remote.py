"""Runtime remoto: mesmo contrato falando com o gateway HTTP (braco nuvem)."""
from .client import RoachClient


class RemoteRuntime(RoachClient):
    def __init__(self, base_url: str, token: str | None = None, timeout: float = 600.0,
                 retries: int = 2, retry_delay_s: float = 0.5):
        super().__init__(base_url=base_url, token=token, timeout=timeout,
                         retries=retries, retry_delay_s=retry_delay_s)


def remote_runtime(base_url: str, token: str | None = None,
                   timeout: float = 600.0, retries: int = 2,
                   retry_delay_s: float = 0.5) -> RemoteRuntime:
    return RemoteRuntime(base_url, token=token, timeout=timeout, retries=retries,
                         retry_delay_s=retry_delay_s)
