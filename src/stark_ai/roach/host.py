"""Capacidades do host (a 'maquina') no protocolo Roach.

E o aperto de mao (HELLO): o cerebro descobre CPU/RAM/GPU, motores presentes
e modelos baixados — e decide perfis/escalonamento sem assumir nada.
"""
import ctypes
import platform
import shutil
import subprocess

from .. import config
from ..hardware import Hardware
from ..models import REGISTRY


def capabilities(hw: Hardware) -> dict:
    return {
        "protocol": "roach/1",
        "cpu_threads": hw.cpu_threads,
        "ram_gb": hw.ram_gb,
        "gpu": hw.gpu_name,
        "vram_gb": hw.vram_gb,
        "cuda": hw.cuda_available,
        "budget_gb": round(hw.budget_gb(), 2),
        "profile": hw.recommended_profile(),
        "engines": {
            "llama_cuda": config.llama_server_exe(True).exists(),
            "llama_cpu": config.llama_server_exe(False).exists(),
            "ollama": (config.OLLAMA_DIR / "ollama.exe").exists(),
        },
        "models": {mid: spec.downloaded() for mid, spec in REGISTRY.items()},
    }


def gpu_telemetry() -> dict:
    """Temperatura/potencia/memoria da GPU via nvidia-smi (None se indisponivel)."""
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"temp_c": None, "power_w": None, "mem_used_mib": None}
    try:
        out = subprocess.run(
            [smi, "--query-gpu=temperature.gpu,power.draw,memory.used",
             "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10).stdout.strip()
        t, w, m = (float(x) for x in out.split(",")[:3])
        return {"temp_c": t, "power_w": w, "mem_used_mib": m}
    except Exception:
        return {"temp_c": None, "power_w": None, "mem_used_mib": None}


class _PowerStatus(ctypes.Structure):
    _fields_ = [("ac_line", ctypes.c_byte), ("battery_flag", ctypes.c_byte),
                ("battery_life_percent", ctypes.c_byte), ("reserved1", ctypes.c_byte),
                ("battery_life_time", ctypes.c_ulong), ("battery_full_life_time", ctypes.c_ulong)]


def battery_status() -> dict | None:
    """Bateria do Windows (GetSystemPowerStatus): AC ligado? percentual? (None fora do Windows)."""
    if platform.system() != "Windows":
        return None
    try:
        st = _PowerStatus()
        if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(st)):
            return None
        pct = st.battery_life_percent & 0xFF  # c_byte e' signed: 255 vira -1
        return {"ac_power": bool(st.ac_line),
                "percent": None if pct > 100 else int(pct)}  # 255 = desconhecido
    except Exception:
        return None


_cpu_last: tuple[int, int, float] | None = None


def system_cpu_percent() -> float | None:
    """Uso de CPU do sistema (Windows GetSystemTimes); None na 1ª amostra/fora do Windows."""
    global _cpu_last
    if platform.system() != "Windows":
        return None
    try:
        class FT(ctypes.Structure):
            _fields_ = [("lo", ctypes.c_ulong), ("hi", ctypes.c_ulong)]

        idle, kern, user = FT(), FT(), FT()
        if not ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle),
                                                     ctypes.byref(kern), ctypes.byref(user)):
            return None
        val = lambda f: (f.hi << 32) | f.lo  # noqa: E731
        now = (val(idle), val(kern) + val(user))
        import time
        t = time.time()
        prev, _cpu_last = _cpu_last, (*now, t)
        if prev is None:
            return None
        idle_d = now[0] - prev[0]
        total_d = now[1] - prev[1]
        return round(max(0.0, min(100.0, 100.0 * (1 - idle_d / total_d))), 1) if total_d else None
    except Exception:
        return None


def telemetry() -> dict:
    """Snapshot de higiene termica/energetica p/ as decisoes do nucleo."""
    return {"gpu": gpu_telemetry(), "battery": battery_status(),
            "cpu_percent": system_cpu_percent()}


def hygiene_decision(temp_c: float | None, ac_power: bool | None, percent: int | None,
                     model_id: str, eco: bool = False) -> dict:
    """Politica termica pura: limita tok/s e/ou sugere modelo leve. Testavel sem hardware.

    Modo silencioso (eco): teto base de 25 tok/s (trabalho constante, sem picos de
    ventoinha) e limiares mais baixos (78°C limita a 15 tok/s).
    """
    throttle = None
    downgrade = None
    reasons: list[str] = []
    if eco:
        throttle, reasons = 25, reasons + ["modo silencioso"]
    if temp_c is not None and temp_c >= 88:
        throttle, reasons = 15, reasons + [f"GPU a {temp_c:.0f}°C"]
    elif temp_c is not None and temp_c >= (78 if eco else 83):
        throttle, reasons = 15 if eco else 30, reasons + [f"GPU a {temp_c:.0f}°C"]
    if ac_power is False:
        reasons.append("na bateria")
        if throttle is None:
            throttle = 30
        if percent is not None and percent < 20:
            downgrade, reasons = "qwen3-1.7b", reasons + [f"bateria em {percent}%"]
    if temp_c is not None and temp_c >= 88:
        downgrade = downgrade or "qwen3-1.7b"
    applied = bool(reasons and (throttle or downgrade))
    return {"throttle_tps": throttle if applied else None,
            "downgrade_to": downgrade if applied else None,
            "reasons": reasons if applied else []}
