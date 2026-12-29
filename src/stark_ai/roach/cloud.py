"""Braco nuvem do Roach: o mesmo protocolo roach/1 servido por HTTP.

Um gateway HTTP minimo (stdlib) expoe o nucleo para outra maquina — servidor
pequeno ou datacenter. O cliente fala com HttpTransport; o gestor e o mesmo
Roach (orcamento, termica, e-token) dos dois lados. Padrao: bind em
127.0.0.1; para expor, --host 0.0.0.0 explicito e ROACH_CLOUD_TOKEN (Bearer)
recomendado/obrigatorio fora do localhost.

Uso:
    python -m stark_ai.roach.cloud --port 8799 [--host 0.0.0.0]
    # cliente: RoachRuntime(HttpTransport("http://host:8799", token=...))
"""
import argparse
import hmac
import json
import os
import ssl
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import protocol as P

MAX_BODY_BYTES = 2_000_000
MAX_INFLIGHT = 32
_INFLIGHT = threading.BoundedSemaphore(MAX_INFLIGHT)


def make_handler(core, token: str | None = None):
    write_lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RoachCloud/1"
        timeout = 30  # anti slowloris: socket sem falar por 30s cai

        def log_message(self, fmt, *args):  # silencioso (log vai p/ quem chama)
            pass

        def _authed(self) -> bool:
            if not token:
                return True
            given = self.headers.get("Authorization", "")
            return hmac.compare_digest(given, f"Bearer {token}")

        def _send_json(self, code: int, obj: dict) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json_retry(self) -> None:
            body = json.dumps({"ok": False,
                               "error": "gateway ocupado (limite simultaneo)"}).encode()
            self.send_response(429)
            self.send_header("Content-Type", "application/json")
            self.send_header("Retry-After", "1")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in ("/health", "/"):
                if not self._authed():
                    self._send_json(401, {"ok": False, "error": "token invalido"})
                    return
                self._send_json(200, {"ok": True, "protocol": "roach/1",
                                      "transport": "http",
                                      "etoken": dict(getattr(core, "_etoken", {}))})
            else:
                self._send_json(404, {"ok": False, "error": "rota desconhecida"})

        def do_POST(self):
            if self.path.split("?")[0] not in ("/roach/1", "/roach"):
                self._send_json(404, {"ok": False, "error": "rota desconhecida"})
                return
            if not self._authed():
                self._send_json(401, {"ok": False, "error": "token invalido"})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = -1
            if length < 0 or length > MAX_BODY_BYTES:
                # drena (sem guardar) ate um teto antes de responder: fechar com
                # corpo nao lido derruba a conexao com RST no cliente
                remaining = min(length, MAX_BODY_BYTES + 65536) if length > 0 else 0
                try:
                    while remaining > 0:
                        chunk = self.rfile.read(min(65536, remaining))
                        if not chunk:
                            break
                        remaining -= len(chunk)
                except Exception:
                    pass
                self.close_connection = True
                self._send_json(413, {"ok": False, "error": "corpo excede o limite"})
                return
            if not _INFLIGHT.acquire(blocking=False):
                self.close_connection = True
                self._send_json_retry()
                return
            try:
                msg = P.decode(self.rfile.read(length).decode("utf-8"))
            except Exception as e:
                _INFLIGHT.release()
                self._send_json(400, {"ok": False, "error": f"mensagem invalida: {e}"})
                return
            stream = "stream=1" in self.path
            if not stream:
                try:
                    self._send_json(200, core.handle(msg))
                finally:
                    _INFLIGHT.release()
                return
            # Streaming NDJSON: TOKENs saem conforme o nucleo emite.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()

            def emit(piece, model_id=None, kind="content"):
                line = (json.dumps({"v": P.VERSION, "id": msg.get("id"),
                                    "type": P.TOKEN,
                                    "payload": {"text": piece,
                                                "model_id": model_id,
                                                "kind": kind}},
                                   ensure_ascii=False) + "\n").encode()
                with write_lock:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()

            try:
                resp = core.handle(msg, emit_token=emit)
            finally:
                _INFLIGHT.release()
            line = (json.dumps(resp, ensure_ascii=False) + "\n").encode()
            with write_lock:
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(line), line))
                self.wfile.flush()

    return Handler


def serve(core, host: str = "127.0.0.1", port: int = 8799,
          token: str | None = None, tls_cert: str | None = None,
          tls_key: str | None = None) -> ThreadingHTTPServer:
    loopback = host in ("127.0.0.1", "localhost", "::1")
    if bool(tls_cert) != bool(tls_key):
        raise ValueError("TLS exige --tls-cert e --tls-key juntos")
    if not loopback and not (tls_cert and tls_key):
        raise ValueError("bind externo exige TLS: passe tls_cert= e tls_key=")
    if host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise ValueError("bind externo exige token: passe token= ou defina ROACH_CLOUD_TOKEN")
    server = ThreadingHTTPServer((host, port), make_handler(core, token))
    if tls_cert or tls_key:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(tls_cert, tls_key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="roach-cloud",
                                 description="Gateway HTTP do nucleo Roach (braco nuvem)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8799)
    ap.add_argument("--token-env", default="ROACH_CLOUD_TOKEN",
                    help="variavel de ambiente com o Bearer exigido (padrao ROACH_CLOUD_TOKEN)")
    ap.add_argument("--tls-cert", default=None, help="certificado PEM (exige --tls-key)")
    ap.add_argument("--tls-key", default=None, help="chave privada PEM (exige --tls-cert)")
    args = ap.parse_args(argv)
    from .core import RoachCore
    token = os.environ.get(args.token_env) or None
    if args.host not in ("127.0.0.1", "localhost", "::1") and not token:
        raise SystemExit("bind externo exige token: defina ROACH_CLOUD_TOKEN")
    if args.host not in ("127.0.0.1", "localhost", "::1") and not (
            args.tls_cert and args.tls_key):
        raise SystemExit("bind externo exige TLS: defina --tls-cert e --tls-key")
    server = serve(RoachCore(), host=args.host, port=args.port, token=token,
                   tls_cert=args.tls_cert, tls_key=args.tls_key)
    scheme = "https" if args.tls_cert else "http"
    print(f"[roach-cloud] {scheme}://{args.host}:{args.port}/roach/1 "
          f"(token={'sim' if token else 'nao'})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
