"""Roach — Runtime Orchestration And Communication Host.

Linguagem e transporte entre o cerebro (modelos) e a maquina (host):
protocolo versionado (roach/1), escalonamento por orcamento de memoria
com carga/expulsao sob demanda e telemetria. Ver docs/ROACH.md.
"""

from .protocol import VERSION
from .runtime import RoachRuntime

__all__ = ["RoachRuntime", "VERSION"]
