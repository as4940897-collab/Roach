"""stark-roach — SDK cliente do runtime Roach (protocolo roach/1)."""

from .client import RoachClient, RoachConfig, RoachError, RoachResult
from .local import LocalRuntime, local_runtime
from .remote import RemoteRuntime, remote_runtime

__all__ = [
    "RoachClient", "RoachConfig", "RoachError", "RoachResult",
    "LocalRuntime", "local_runtime", "RemoteRuntime", "remote_runtime",
]
__version__ = "1.0.0"
