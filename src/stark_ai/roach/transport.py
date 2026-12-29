"""Transportes Roach: como as mensagens viajam entre cerebro e maquina.

- InProcessTransport: chamada direta no mesmo processo (zero overhead).
- PipeTransport: subprocesso isolado conversando por JSONL em stdin/stdout
  (worker.py) — o cerebro pode travar/reiniciar sem derrubar o host.
- SupervisedPipeTransport: pipe com supervisor —detecta worker morto,
  renasce o subprocesso e reaplica o CONFIG (perfil Lite) automaticamente.
Todos implementam request(msg, on_token) -> payload da RESPONSE.
"""
import os
import subprocess
import sys
import threading
import time

from ..config import ROOT
from . import protocol as P


def _worker_cmd_env() -> tuple[list[str], dict]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    cmd = [sys.executable, "-m", "stark_ai.roach.worker"]
    return cmd, env


class _Base:
    cmd: list[str] | None = None
    env: dict | None = None

    def _spawn_proc(self) -> subprocess.Popen:
        cmd, env = self.cmd, self.env
        if cmd is None:
            cmd, env = _worker_cmd_env()
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", bufsize=1,
                                env=env, cwd=str(ROOT))


class InProcessTransport(_Base):
    def __init__(self, core):
        self.core = core

    def request(self, msg: dict, on_token=None) -> dict:
        resp = self.core.handle(msg, emit_token=on_token)
        if not resp.get("ok"):
            raise RuntimeError(resp["payload"].get("error", "erro Roach"))
        return resp["payload"]

    def close(self) -> None:
        self.core.shutdown()

    def stats(self) -> dict:
        return {"mode": "in-process", "supervised": False, "alive": True, "restarts": 0}


class _Pending:
    """Um pedido em voo no pipe: a thread leitora entrega TOKENs e a RESPONSE por ID."""
    __slots__ = ("event", "result", "error", "on_token")

    def __init__(self, on_token):
        self.event = threading.Event()
        self.result: dict | None = None
        self.error: str | None = None
        self.on_token = on_token


class PipeTransport(_Base):
    """Pipe (v1.11): leitor dedicado + demux por ID — pedidos concorrentes nao
    se serializam mais no transporte; quem serializa inferencia e' o nucleo
    (trava fina de GPU), STATUS/EMBED/WARM respondem durante geracao longa."""

    def __init__(self, proc: subprocess.Popen, request_timeout: float = 900.0):
        self.proc = proc
        self.request_timeout = max(0.1, float(request_timeout))
        self.on_notify = None  # callback(payload) p/ mensagens NOTIFY assincronas do nucleo
        self._pendings: dict[int, _Pending] = {}
        self._retired_ids: set[int] = set()
        self._pend_lock = threading.Lock()
        self._write_lock = threading.Lock()
        self._closed = False
        self._reader: threading.Thread | None = None
        self._reader_for = None
        self._start_reader()

    @classmethod
    def spawn(cls) -> "PipeTransport":
        cmd, env = _worker_cmd_env()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", bufsize=1,
                                env=env, cwd=str(ROOT))
        obj = cls(proc)
        obj.cmd, obj.env = cmd, env
        return obj

    # ---------------- leitor dedicado (demux) ----------------
    def _start_reader(self) -> None:
        # Um leitor por processo, sempre: dois readline() no mesmo TextIOWrapper
        # roubam linhas um do outro (o spawn supervisionado montava dois).
        proc = self.proc
        if (self._reader is not None and self._reader_for is proc
                and self._reader.is_alive()):
            return
        self._reader_for = proc
        self._reader = threading.Thread(target=self._read_loop, args=(proc,),
                                        daemon=True, name="roach-pipe-reader")
        self._reader.start()

    def _read_loop(self, proc: subprocess.Popen) -> None:
        try:
            assert proc.stdout
            while True:
                line = proc.stdout.readline()
                if not line:
                    break
                try:
                    resp = P.decode(line)
                except Exception:
                    continue
                if resp["type"] == P.NOTIFY:  # evento assincrono do nucleo: nao tem id de pedido
                    if self.on_notify:
                        try:
                            self.on_notify(resp["payload"])
                        except Exception:
                            pass  # assinante quebrado nunca derruba o leitor
                    continue
                with self._pend_lock:
                    pend = self._pendings.get(resp.get("id"))
                if pend is None:
                    continue  # RESPONSE tardia/id desconhecido: ignora
                if resp["type"] == P.TOKEN:
                    if pend.on_token:
                        try:
                            pend.on_token(resp["payload"]["text"],
                                          resp["payload"].get("model_id"),
                                          resp["payload"].get("kind", "content"))
                        except Exception:
                            pass  # callback do cliente nao derruba o leitor
                    continue
                if resp["type"] == P.RESPONSE:
                    with self._pend_lock:
                        self._pendings.pop(resp.get("id"), None)
                    if resp.get("ok"):
                        pend.result = resp["payload"]
                    else:
                        pend.error = resp["payload"].get("error", "erro Roach")
                    pend.event.set()
        except Exception:
            pass
        finally:
            self._fail_all(proc, "worker Roach morreu (stdout fechou)")

    def _fail_all(self, proc: subprocess.Popen, error: str) -> None:
        if self.proc is not proc:
            return  # leitor velho de um proc ja substituido pelo supervisor
        with self._pend_lock:
            pendings = list(self._pendings.values())
            self._pendings.clear()
        for pend in pendings:
            pend.error = error
            pend.event.set()

    def _replace_proc(self, new_proc: subprocess.Popen) -> None:
        old = self.proc
        self._fail_all(old, "worker Roach reiniciado pelo supervisor")
        self.proc = new_proc
        self._start_reader()

    # ---------------- chamadas ----------------
    def request(self, msg: dict, on_token=None) -> dict:
        if self._closed:
            raise RuntimeError("transporte Roach fechado")
        timeout_s = getattr(self, "request_timeout", 900.0)
        pend = _Pending(on_token)
        with self._pend_lock:
            if msg["id"] in self._pendings:
                raise RuntimeError(f"pedido ja em andamento: id={msg['id']}")
            if msg["id"] in self._retired_ids:
                raise RuntimeError(f"id de pedido aposentado ate fechar transporte: id={msg['id']}")
            self._pendings[msg["id"]] = pend
        try:
            with self._write_lock:
                assert self.proc.stdin
                self.proc.stdin.write(P.encode(msg) + "\n")
                self.proc.stdin.flush()
        except Exception as e:
            with self._pend_lock:
                self._pendings.pop(msg["id"], None)
                self._retired_ids.add(msg["id"])
            raise RuntimeError(f"worker Roach nao aceitou o pedido: {e}") from e
        if not pend.event.wait(timeout=timeout_s):
            with self._pend_lock:
                self._pendings.pop(msg["id"], None)
                self._retired_ids.add(msg["id"])
            raise TimeoutError(f"worker Roach nao respondeu em {timeout_s:g}s")
        if pend.error is not None:
            raise RuntimeError(pend.error)
        return pend.result if pend.result is not None else {}

    # compat: nome antigo usado na reaplicacao de CONFIG do supervisor
    # (explícito na base: no supervisor, self.request voltaria p/ ensure_alive)
    def _raw_call(self, msg: dict, on_token=None) -> dict:
        return PipeTransport.request(self, msg, on_token)

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._fail_all(self.proc, "transporte Roach fechado")
        try:
            if self.proc.stdin and self.proc.poll() is None:
                with self._write_lock:
                    self.proc.stdin.write(P.encode(P.make_msg(P.SHUTDOWN, 0)) + "\n")
                    self.proc.stdin.flush()
            self.proc.wait(timeout=5)
        except Exception:
            try:
                self.proc.kill()
            except Exception:
                pass
        finally:
            for handle in (self.proc.stdin, self.proc.stdout):
                if handle:
                    try:
                        handle.close()
                    except Exception:
                        pass


class HttpTransport:
    """Cliente do braco nuvem: mesmo envelope roach/1 sobre HTTP (NDJSON streaming)."""

    def __init__(self, base_url: str, token: str | None = None, timeout: float = 600.0):
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout
        self._closed = False

    def request(self, msg: dict, on_token=None) -> dict:
        import urllib.error
        import urllib.request

        if self._closed:
            raise RuntimeError("transporte Roach fechado")
        headers = {"Content-Type": "application/json"}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        req = urllib.request.Request(
            self.base_url + "/roach/1?stream=1",
            data=P.encode(msg).encode("utf-8"), method="POST", headers=headers)
        try:
            resp = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")
            raise RuntimeError(f"gateway Roach HTTP {e.code}: {body[:200]}") from e
        except Exception as e:
            raise RuntimeError(f"gateway Roach inalcancavel: {e}") from e
        with resp:
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line:
                    continue
                try:
                    env = P.decode(line)
                except Exception:
                    continue
                if env["type"] == P.TOKEN:
                    if on_token:
                        p = env.get("payload") or {}
                        on_token(p.get("text", ""), p.get("model_id"),
                                 p.get("kind", "content"))
                    continue
                if env["type"] == P.RESPONSE:
                    if env.get("ok"):
                        return env.get("payload") or {}
                    raise RuntimeError((env.get("payload") or {}).get(
                        "error", "erro Roach (nuvem)"))
        raise RuntimeError("gateway Roach encerrou sem RESPONSE")

    def close(self) -> None:
        self._closed = True

    def stats(self) -> dict:
        return {"mode": "http", "url": self.base_url}


class SupervisedPipeTransport(PipeTransport):
    """Pipe com supervisor: renasce worker morto e reaplica o ultimo CONFIG."""

    def __init__(self, proc: subprocess.Popen, spawn_cmd=None, spawn_env=None):
        super().__init__(proc)
        self.cmd = spawn_cmd if spawn_cmd is not None else self.cmd
        self.env = spawn_env if spawn_env is not None else self.env
        self._lock = threading.Lock()  # cobre so o renascimento; o voo e' paralelo
        self.restarts = 0
        self.last_restart_at: float | None = None
        self._config_payload: dict | None = None
        self._seq = 900_000

    @classmethod
    def spawn(cls) -> "SupervisedPipeTransport":
        cmd, env = _worker_cmd_env()
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, encoding="utf-8", bufsize=1,
                                env=env, cwd=str(ROOT))
        return cls(proc, spawn_cmd=cmd, spawn_env=env)

    def remember_config(self, payload: dict) -> None:
        self._config_payload = dict(payload)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def ensure_alive(self) -> bool:
        """Renasce o worker se morreu. Retorna True se reiniciou."""
        if self.alive():
            return False
        self._replace_proc(self._spawn_proc())
        self.restarts += 1
        self.last_restart_at = time.time()
        if self._config_payload is not None:
            self._seq += 1
            try:
                self._raw_call(P.make_msg(P.CONFIG, self._seq, self._config_payload))
            except Exception:
                pass  # CONFIG reaplicado no proximo ensure/configure; nao derruba
        return True

    def request(self, msg: dict, on_token=None) -> dict:
        # A trava cobre so renascimento do worker; o voo em si e' paralelo (demux por ID).
        with self._lock:
            self.ensure_alive()
        return self._raw_call(msg, on_token)

    def stats(self) -> dict:
        return {"mode": "pipe-supervisionado", "supervised": True,
                "alive": self.alive(), "restarts": self.restarts,
                "last_restart_at": self.last_restart_at}
