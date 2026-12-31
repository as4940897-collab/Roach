"""Ponto de entrada do Roach (1 processo, sem janela e sem subprocessos).

Chamado pelo RoachApp.exe (shim csc no MSIX ou exe autocontido):
    runtime\\python.exe -S -m stark_ai.roach.launcher_entry [--port 8799] [--no-browser]
    runtime\\python.exe -S -m stark_ai.roach.launcher_entry --gateway [--port 8799]

Modo padrao (app): sobe o gateway local do nucleo Roach em 127.0.0.1 e abre o
painel /ui no navegador. Nada de modelo/GGUF embutido: o pacote e so o runtime.
Se ja houver um Roach respondendo na porta, apenas abre o painel dele.
Modo --gateway: sobe o HTTP headless (stdout com a URL), para servidor/cloud.
"""
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path


def _junction(link: Path, target: Path) -> None:
    if link.exists() or link.is_symlink() or not target.exists():
        return
    link.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)],
                   capture_output=True, text=True)


def _prepare_root(pkg: Path) -> Path:
    user_root = (Path(os.environ.get("LOCALAPPDATA", str(pkg))) /
                 "STARK TECHNOLOGISE" / "Roach")
    try:
        for name in ("models", "engines", "src"):
            _junction(user_root / name, pkg / name)
        for name in ("data", "logs"):
            (user_root / name).mkdir(parents=True, exist_ok=True)
        return user_root
    except Exception:
        return pkg


def _healthy(port: int, timeout: float = 1.0) -> bool:
    """True se ha um Roach vivo na porta (mesmo que /health exija token)."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health",
                                    timeout=timeout) as resp:
            return resp.status == 200
    except urllib.error.HTTPError as e:
        # Gateway com token/tenants responde 401/403 em /health: esta vivo.
        return e.code in (401, 403)
    except Exception:
        return False


def _parse_port(argv: list[str], default: int = 8799) -> int:
    for i, arg in enumerate(list(argv)):
        if arg == "--port" and i + 1 < len(argv):
            try:
                return int(argv[i + 1]), argv
            except ValueError:
                pass
        if arg.startswith("--port="):
            try:
                return int(arg.split("=", 1)[1]), argv
            except ValueError:
                pass
    return default, argv


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else sys.argv[1:])
    env_pkg = os.environ.get("STARK_PKG_DIR")
    pkg = Path(env_pkg).resolve() if env_pkg else \
        Path(__file__).resolve().parents[3]  # src/stark_ai/roach -> raiz do pacote
    root = _prepare_root(pkg)
    os.environ["STARK_ROOT"] = str(root)
    os.environ.setdefault("ROACH_TEMP2_CONSENT", "0")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")
    for extra in (str(root / "src"), str(pkg / "src")):
        if extra not in sys.path:
            sys.path.insert(0, extra)

    if "--gateway" in argv:
        argv.remove("--gateway")
        from .cloud import main as cloud_main
        return cloud_main(argv)

    port, argv = _parse_port(argv)
    no_browser = ("--no-browser" in argv or
                  os.environ.get("ROACH_NO_BROWSER") == "1")
    url = f"http://127.0.0.1:{port}/ui"

    if _healthy(port):
        if not no_browser:
            webbrowser.open(url)
        return 0

    from .cloud import serve
    from .core import RoachCore
    try:
        server = serve(RoachCore(), host="127.0.0.1", port=port)
    except OSError:
        # Outra instancia subiu no meio do caminho: reusa o painel dela.
        if _healthy(port):
            if not no_browser:
                webbrowser.open(url)
            return 0
        raise

    print(f"[roach] painel em {url}", flush=True)

    if not no_browser:
        def _open_when_ready() -> None:
            for _ in range(50):
                if _healthy(port, timeout=0.5):
                    break
                time.sleep(0.15)
            webbrowser.open(url)
        threading.Thread(target=_open_when_ready, daemon=True,
                         name="roach-open-ui").start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
