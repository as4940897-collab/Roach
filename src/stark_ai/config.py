"""Caminhos centrais do Stark AI. Nada de caminho absoluto espalhado no codigo."""
import os
from pathlib import Path


def resolve_root(src_root: Path, cwd: Path | None = None,
                 env: dict | None = None) -> Path:
    """Raiz dos dados: STARK_ROOT > arvore do projeto > diretorio atual.

    Rodando do fonte, src_root ja e' a raiz do projeto. Instalado como pacote
    (site-packages), a raiz vem do ambiente ou do cwd onde o usuario guarda
    models/ e engines/.
    """
    env = os.environ if env is None else env
    cwd = Path.cwd() if cwd is None else cwd
    if env.get("STARK_ROOT"):
        return Path(env["STARK_ROOT"]).expanduser().resolve()
    marcadores = ("pyproject.toml", "models", "engines")
    if any((src_root / m).exists() for m in marcadores):
        return src_root
    return cwd


ROOT = resolve_root(Path(__file__).resolve().parents[2])   # .../Stark AI
ENGINES_DIR = ROOT / "engines"
MODELS_DIR = ROOT / "models" / "gguf"
LOGS_DIR = ROOT / "logs"
DATA_DIR = ROOT / "data"

LLAMA_CUDA_DIR = ENGINES_DIR / "llama.cpp-cuda"
LLAMA_CPU_DIR = ENGINES_DIR / "llama.cpp-cpu"
OLLAMA_DIR = ENGINES_DIR / "ollama"
UV_EXE = ENGINES_DIR / "uv" / "uv.exe"


def llama_server_exe(prefer_cuda: bool = True) -> Path:
    """Binario do servidor. CUDA se disponivel (e nao forcado p/ CPU via env)."""
    if os.environ.get("STARK_DEVICE", "").lower() == "cpu":
        prefer_cuda = False
    cuda = LLAMA_CUDA_DIR / "llama-server.exe"
    cpu = LLAMA_CPU_DIR / "llama-server.exe"
    if prefer_cuda and cuda.exists():
        return cuda
    return cpu


def llama_cli_exe(prefer_cuda: bool = True) -> Path:
    exe = llama_server_exe(prefer_cuda)
    cand = exe.with_name("llama-cli.exe")
    return cand if cand.exists() else exe


def llama_bench_exe(prefer_cuda: bool = True) -> Path:
    exe = llama_server_exe(prefer_cuda)
    return exe.with_name("llama-bench.exe")
