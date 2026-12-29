"""Worker Roach isolado: le JSONL do stdin, responde JSONL no stdout.

Uso: python -m stark_ai.roach.worker   (ou PipeTransport.spawn())
TOKENs de inferencia sao emitidos como linhas proprias, flush a cada token.

v1.11 — despacho paralelo: cada pedido roda na sua thread; o nucleo continua
serializando inferencia na GPU (trava fina), mas STATUS/EMBED/WARM nao ficam
presos atras de uma geracao longa. ROACH_PARALLEL=0 volta ao loop serial antigo.
"""
import os
import sys
import threading
import traceback

from . import protocol as P
from .core import RoachCore


def main() -> int:
    for stream in (sys.stdin, sys.stdout):  # pipe e' UTF-8 nas duas pontas
        try:
            stream.reconfigure(encoding="utf-8", line_buffering=True)
        except Exception:
            pass
    core = RoachCore()
    write_lock = threading.Lock()

    def send(obj: dict) -> None:
        with write_lock:  # linhas nunca se misturam, mesmo com varias threads
            sys.stdout.write(P.encode(obj) + "\n")
            sys.stdout.flush()

    def _notify(level, source, title, message, data=None):
        try:
            send(P.make_msg(P.NOTIFY, 0, {"level": level, "source": source,
                                          "title": title, "message": message,
                                          "data": data or {}}))
        except Exception:
            pass

    core.set_notify_cb(_notify)

    def emit_for(req_id):
        def emit(piece: str, model_id: str, kind: str = "content") -> None:
            try:
                send(P.make_msg(P.TOKEN, req_id,
                                {"text": piece, "model_id": model_id, "kind": kind}))
            except Exception:
                pass
        return emit

    def handle_line(line: str) -> bool:
        """Processa uma linha; True se foi SHUTDOWN (encerrar apos responder)."""
        try:
            msg = P.decode(line)
        except Exception as e:
            send({"v": P.VERSION, "id": None, "type": P.RESPONSE, "ok": False,
                  "payload": {"error": f"protocolo invalido: {e}"}})
            return False
        resp = core.handle(msg, emit_token=emit_for(msg["id"]))
        send(resp)
        return msg["type"] == P.SHUTDOWN

    if os.environ.get("ROACH_PARALLEL", "1") == "0":  # valvula: comportamento pre-v1.11
        for line in sys.stdin:
            if not line.strip():
                continue
            if handle_line(line):
                break
        return 0

    stop = threading.Event()
    workers: list[threading.Thread] = []
    try:
        max_inflight = int(os.environ.get("ROACH_WORKER_MAX_INFLIGHT", "32"))
    except ValueError:
        max_inflight = 32
    max_inflight = max(1, min(256, max_inflight))
    inflight = threading.BoundedSemaphore(max_inflight)

    def dispatch(line: str) -> None:
        try:
            if handle_line(line):
                stop.set()
        except Exception:
            traceback.print_exc(file=sys.stderr)  # stdout e' protocolo: nunca escrever nele
        finally:
            inflight.release()

    def reader() -> None:
        try:
            for line in sys.stdin:
                if not line.strip():
                    continue
                if not inflight.acquire(blocking=False):
                    try:
                        msg = P.decode(line)
                        req_id = msg["id"]
                        send({"v": P.VERSION, "id": req_id, "type": P.RESPONSE,
                              "ok": False,
                              "payload": {"error": "gateway ocupado (limite simultaneo)"}})
                    except Exception:
                        pass
                    continue
                t = threading.Thread(target=dispatch, args=(line,),
                                     daemon=True, name="roach-req")
                t.start()
                workers.append(t)
                if len(workers) > 64:  # poda p/ a lista nao crescer sem fim
                    workers[:] = [w for w in workers if w.is_alive()]
                if stop.is_set():
                    break
        except Exception:
            pass
        finally:
            stop.set()  # EOF do stdin (host sumiu): encerra sem pendurar o processo

    threading.Thread(target=reader, daemon=True, name="roach-reader").start()
    stop.wait()
    for t in list(workers):  # SHUTDOWN ja esperou as travas; EOF nao espera geracao infinita
        t.join(timeout=10)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
