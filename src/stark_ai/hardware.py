"""Deteccao de hardware (stdlib apenas) e perfil de execucao recomendado."""
import ctypes
import os
import platform
import shutil
import subprocess
from dataclasses import dataclass


@dataclass(frozen=True)
class Hardware:
    cpu: str
    cpu_threads: int
    ram_gb: float
    gpu_name: str | None
    vram_gb: float | None          # None = sem GPU dedicada detectada
    cuda_available: bool

    # ---------------- perfil ----------------
    def usable_vram_gb(self, reserve_gb: float = 1.0) -> float:
        """VRAM que podemos ocupar sem brigar com o desktop/SO."""
        if self.vram_gb:
            return max(0.0, self.vram_gb - reserve_gb)
        return 0.0

    def usable_ram_gb(self, frac: float = 0.55) -> float:
        return self.ram_gb * frac

    def budget_gb(self) -> float:
        """Orcamento p/ modelos simultaneos: VRAM se houver GPU, senao RAM."""
        return self.usable_vram_gb() or self.usable_ram_gb()

    def recommended_profile(self) -> str:
        if self.vram_gb and self.vram_gb >= 6:
            return "performance (GPU integral, ctx 8192)"
        if self.vram_gb and self.vram_gb >= 3:
            return "balanced (GPU parcial)"
        if self.ram_gb >= 8:
            return "eco (CPU, modelos 1.5B-3B Q4)"
        return "ultra-eco (CPU, modelo 1.5B Q3/Q4, ctx 4096)"


def _ram_gb() -> float:
    if platform.system() == "Windows":
        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS(); m.dwLength = ctypes.sizeof(MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)):
            return m.ullTotalPhys / (1024 ** 3)
    total = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    return total / (1024 ** 3)


def _gpu() -> tuple[str | None, float | None]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return None, None
    try:
        out = subprocess.run(
            [smi, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=15).stdout.strip().splitlines()
        if out:
            name, mib = out[0].split(",", 1)
            return name.strip(), int(mib.strip()) / 1024.0
    except Exception:
        pass
    return None, None


def detect() -> Hardware:
    gpu_name, vram = _gpu()
    return Hardware(
        cpu=platform.processor() or platform.machine(),
        cpu_threads=os.cpu_count() or 4,
        ram_gb=round(_ram_gb(), 1),
        gpu_name=gpu_name,
        vram_gb=round(vram, 1) if vram else None,
        cuda_available=vram is not None,
    )
