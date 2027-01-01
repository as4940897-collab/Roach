"""Braco nuvem do Roach: o mesmo protocolo roach/1 servido por HTTP.

Gateway HTTP minimo (stdlib) que expoe o nucleo para outra maquina — servidor
pequeno ou datacenter. Cliente fala com HttpTransport/SDK; o gestor e o mesmo
Roach (orcamento, termica, e-token) dos dois lados.

Seguranca e operacao:
- padrao: bind em 127.0.0.1 (uso local). Expor exige token de admin, licenca
  com server_allowed e TLS (cert/key) ou proxy TLS declarado;
- admin (CONFIG, SHUTDOWN, DIAGNOSE, GUARDIAN, TRAIN, SENTINEL, DRAWER, register_models) x clientes/tenants
  (HELLO, INFER, EMBED, STATUS, WARM, WEB_SEARCH) com chave propria por
  tenant e cota diaria persistida (tenants.py);
- register_models via gateway exige ROACH_MODEL_ROOTS definido no servidor;
- metricas basicas e log JSONL de acesso (sem conteudo) em logs/gateway.jsonl;
  GET /metrics exige admin.

Uso:
    python -m stark_ai.roach.cloud --port 8799
    python -m stark_ai.roach.cloud --config roach-server.json
"""
import argparse
import hmac
import json
import os
import secrets
import ssl
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from . import protocol as P
from .tenants import TenantStore, TenantUsage
from .version import ROACH_VERSION

_WRITE_LOCK = threading.Lock()
MAX_BODY_BYTES = 2_000_000
MAX_INFLIGHT = 32
_INFLIGHT = threading.BoundedSemaphore(MAX_INFLIGHT)
MAX_GATEWAY_LOG_BYTES = 2_000_000

# Tipos que um cliente/tenant pode pedir. Admin pode tudo.
CLIENT_TYPES = {P.HELLO, P.INFER, P.EMBED, P.STATUS, P.WARM, P.WEB_SEARCH}
BILLABLE_TYPES = {P.INFER, P.EMBED, P.WEB_SEARCH}

CSP_UI = ("default-src 'none'; img-src 'self' data:; "
          "style-src 'unsafe-inline'; script-src 'unsafe-inline'; "
          "connect-src 'self'; base-uri 'none'; form-action 'none'; "
          "frame-ancestors 'none'")

_UI_HTML = """<!doctype html>
<html lang="pt-BR">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Stark Roach</title>
<style>
:root{color-scheme:dark}
*{box-sizing:border-box}
body{margin:0;background:#0a0a0c;color:#e8e8ea;font-family:"Segoe UI",system-ui,sans-serif;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:24px}
main{width:min(720px,100%)}
header{display:flex;align-items:center;gap:18px;margin-bottom:22px}
header img{width:76px;height:76px;object-fit:contain}
h1{margin:0;font-size:30px;letter-spacing:.32em;font-weight:600;color:#f4f4f6}
.sub{color:#9a9aa2;font-size:13px;margin-top:4px}
.pill{display:inline-flex;align-items:center;gap:8px;border:1px solid #26262c;border-radius:999px;padding:4px 12px;font-size:12px;color:#c8c8ce;background:#111114}
.dot{width:8px;height:8px;border-radius:50%;background:#3ddc84;box-shadow:0 0 8px #3ddc84}
.dot.off{background:#e5484d;box-shadow:0 0 8px #e5484d}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:14px;margin-top:18px}
.card{background:#111114;border:1px solid #232329;border-radius:12px;padding:16px}
.card h2{margin:0 0 10px;font-size:11px;text-transform:uppercase;letter-spacing:.16em;color:#8b8b94;font-weight:600}
.card .v{font-size:15px;color:#f2f2f4;line-height:1.55;word-break:break-word}
.card .v small{color:#9a9aa2}
.tokbar{display:flex;gap:8px;margin-top:14px;flex-wrap:wrap}
.tokbar input{flex:1;min-width:180px;background:#111114;border:1px solid #2e2e36;border-radius:8px;padding:9px 12px;color:#e8e8ea;font-size:13px}
.note{margin-top:18px;color:#8b8b94;font-size:13px;line-height:1.65}
code{background:#17171b;border:1px solid #26262c;border-radius:5px;padding:1px 6px;font-size:12px;color:#d6d6dc}
footer{display:flex;justify-content:space-between;align-items:center;gap:12px;margin-top:20px;flex-wrap:wrap}
button{background:#17171b;color:#e8e8ea;border:1px solid #2e2e36;border-radius:8px;padding:9px 14px;font-size:13px;cursor:pointer}
button:hover{border-color:#55555f;background:#1d1d22}
.muted{color:#77777f;font-size:12px}
</style>
</head>
<body>
<main>
<header>
  <img src="/ui/roach-symbol.png" alt="Roach">
  <div>
    <h1>ROACH</h1>
    <div class="sub">Stark Roach &middot; runtime local &middot; gateway roach/1</div>
  </div>
</header>
<div class="pill"><span class="dot" id="dot"></span><span id="st">conectando...</span></div>
<div class="grid">
  <div class="card"><h2>N&uacute;cleo</h2><div class="v" id="core">&mdash;</div></div>
  <div class="card"><h2>Hardware</h2><div class="v" id="hw">&mdash;</div></div>
  <div class="card"><h2>e-token</h2><div class="v" id="et">&mdash;</div></div>
  <div class="card"><h2>Licen&ccedil;a</h2><div class="v" id="plan">&mdash;</div></div>
  <div class="card"><h2>Limite di&aacute;rio</h2><div class="v" id="free">&mdash;</div></div>
</div>
<div class="tokbar" id="tokbar" style="display:none">
  <input id="tok" type="password" autocomplete="off" placeholder="Token de acesso do gateway (admin ou cliente)">
  <button id="save" type="button">Salvar token</button>
</div>
<p class="note">
Este pacote &eacute; <strong>s&oacute; o runtime Roach</strong> &mdash; sem modelos GGUF e sem motores embutidos.
Ele exp&otilde;e o gateway em <code>POST /roach/1</code> e este painel em <code>/ui</code>.
Para gerar respostas, aponte um motor/modelo (plug-in) ou conecte um Roach servidor via SDK.
Nada &eacute; enviado para fora da m&aacute;quina sem consentimento expl&iacute;cito.
</p>
<footer>
  <span class="muted">Stark Technologise &middot; 100% local por padr&atilde;o</span>
  <button id="stop" type="button">Encerrar Roach</button>
</footer>
</main>
<script>
const $ = (id) => document.getElementById(id);
function token() { return (sessionStorage.getItem('roach_token') || '').trim(); }
function hdrs(extra) {
  const h = Object.assign({}, extra || {});
  if (token()) h['Authorization'] = 'Bearer ' + token();
  return h;
}
async function refresh() {
  try {
    const r = await fetch('/health', {cache: 'no-store', headers: hdrs()});
    if (r.status === 401) {
      $('tokbar').style.display = 'flex';
      $('dot').classList.add('off');
      $('st').textContent = token() ? 'token invalido' : 'token necessario';
      return;
    }
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const h = await r.json();
    $('tokbar').style.display = 'none';
    $('dot').classList.remove('off');
    $('st').textContent = 'em execu\u00e7\u00e3o';
    const hw = h.hardware || {};
    const gpu = hw.gpu ? (hw.gpu + (hw.vram_gb ? ' \u00b7 ' + hw.vram_gb + ' GB VRAM' : ''))
                       : 'sem GPU dedicada';
    $('core').innerHTML = (h.protocol || 'roach/1') +
      '<br><small>v' + (h.version || '') + ' \u00b7 transporte: ' + (h.transport || 'http') + '</small>';
    $('hw').innerHTML = (hw.cpu_threads || '?') + ' threads \u00b7 ' +
      (hw.ram_gb || '?') + ' GB RAM<br><small>' + gpu + '</small>';
    const et = h.etoken || {};
    $('et').innerHTML = et.shadow
      ? 'modo sombra<br><small>medindo sem alterar o tr&aacute;fego</small>'
      : (et.enabled
        ? 'ativo<br><small>or\u00e7amento: ' + (et.input_budget_tokens == null ? 'autom\u00e1tico' : et.input_budget_tokens) + '</small>'
        : 'desligado');
    const lic = h.license || {};
    $('plan').innerHTML = lic.active
      ? (lic.plan_label || lic.plan) + '<br><small>tenant ' + (lic.tenant || '-') +
        (lic.expires_date ? ' \u00b7 at\u00e9 ' + lic.expires_date : '') + '</small>'
      : 'Gratuito<br><small>' + (lic.reason || 'sem licen\u00e7a') + '</small>';
    $('free').innerHTML = (h.free_remaining == null)
      ? 'sem limite'
      : (h.free_remaining + ' pedidos restantes hoje<br><small>limite local e vis\u00edvel</small>');
  } catch (e) {
    $('dot').classList.add('off');
    $('st').textContent = 'sem resposta do n\u00facleo';
  }
}
$('save').addEventListener('click', () => {
  sessionStorage.setItem('roach_token', $('tok').value.trim());
  refresh();
});
$('stop').addEventListener('click', async () => {
  if (!confirm('Encerrar o Roach nesta m\u00e1quina?')) return;
  try {
    const r = await fetch('/shutdown', {method: 'POST', headers: hdrs({'X-Roach-Shutdown': '1'})});
    if (!r.ok) {
      $('st').textContent = r.status === 401 || r.status === 403
        ? 'token de admin necessario para encerrar' : 'falha ao encerrar';
      return;
    }
    $('st').textContent = 'encerrado';
    $('dot').classList.add('off');
  } catch (e) {}
});
refresh();
setInterval(refresh, 3000);
</script>
</body>
</html>
"""


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


class GatewayStats:
    """Metricas em memoria + log JSONL de acesso (sem conteudo de mensagem)."""

    def __init__(self, log_path: str | os.PathLike | None = None):
        self.started = time.time()
        self._lock = threading.Lock()
        self.total = 0
        self.errors = 0
        self.by_type: dict[str, int] = {}
        self.by_status: dict[str, int] = {}
        self.by_tenant: dict[str, int] = {}
        self.latency_sum_ms = 0.0
        self.latency_max_ms = 0.0
        if log_path is None:
            from ..config import ROOT
            self.log_path = ROOT / "logs" / "gateway.jsonl"
        else:
            self.log_path = Path(log_path) if str(log_path) else None

    def record(self, entry: dict) -> None:
        ms = float(entry.get("ms", 0.0))
        with self._lock:
            self.total += 1
            if not entry.get("ok", False):
                self.errors += 1
            t = str(entry.get("type") or "-")
            self.by_type[t] = self.by_type.get(t, 0) + 1
            st = str(entry.get("status"))
            self.by_status[st] = self.by_status.get(st, 0) + 1
            tenant = str(entry.get("tenant") or "-")
            self.by_tenant[tenant] = self.by_tenant.get(tenant, 0) + 1
            self.latency_sum_ms += ms
            self.latency_max_ms = max(self.latency_max_ms, ms)
            if self.log_path is not None:
                self._append(entry)

    def _append(self, entry: dict) -> None:
        try:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            if self.log_path.exists() and \
                    self.log_path.stat().st_size > MAX_GATEWAY_LOG_BYTES:
                self.log_path.replace(self.log_path.with_name(
                    self.log_path.stem + ".old" + self.log_path.suffix))
            with self.log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass  # log quebrado nunca derruba o gateway

    def snapshot(self) -> dict:
        with self._lock:
            total = self.total
            return {
                "uptime_s": round(time.time() - self.started, 1),
                "requests": total,
                "errors": self.errors,
                "by_type": dict(self.by_type),
                "by_status": dict(self.by_status),
                "by_tenant": dict(self.by_tenant),
                "latency_avg_ms": round(self.latency_sum_ms / total, 1) if total else 0.0,
                "latency_max_ms": round(self.latency_max_ms, 1),
            }


def make_handler(core, token: str | None = None, admin_token: str | None = None,
                 tenant_store=None, usage=None, stats=None):
    admin_token = admin_token or token
    if tenant_store is None:
        tenant_store = TenantStore()
    if usage is None:
        usage = TenantUsage()
    if stats is None:
        stats = GatewayStats()
    auth_required = bool(admin_token) or tenant_store.has_any()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        server_version = "RoachCloud/1"
        timeout = 30  # anti slowloris: socket sem falar por 30s cai

        def log_message(self, fmt, *args):  # silencioso (log proprio em JSONL)
            pass

        # ---------------- identidade e resposta ----------------
        def _bearer(self) -> str:
            raw = self.headers.get("Authorization", "")
            if raw.startswith("Bearer "):
                return raw[7:].strip()
            return ""

        def _identify(self):
            """(role, tenant, ok): role 'admin'/'client' ou None."""
            if not auth_required:
                return "admin", None, True
            given = self._bearer()
            if not given:
                return None, None, False
            if admin_token and hmac.compare_digest(given, admin_token):
                return "admin", None, True
            tenant = tenant_store.verify(given)
            if tenant is not None:
                return "client", tenant, True
            return None, None, False

        def _base_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            if getattr(self, "_rid", None):
                self.send_header("X-Roach-Request-Id", self._rid)

        def _send_json(self, code: int, obj: dict, extra_headers: dict | None = None) -> None:
            body = json.dumps(obj, ensure_ascii=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self._base_headers()
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json_retry(self) -> None:
            self._send_json(429, {"ok": False,
                                  "error": "gateway ocupado (limite simultaneo)"},
                            {"Retry-After": "1"})

        def _send_bytes(self, code: int, ctype: str, body: bytes,
                        extra_headers: dict | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self._base_headers()
            for k, v in (extra_headers or {}).items():
                self.send_header(k, v)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _record(self, t0: float, type_: str | None, status, ok: bool,
                    role: str | None, tenant_id: str | None) -> None:
            stats.record({
                "ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
                "request_id": getattr(self, "_rid", ""),
                "remote": self.client_address[0] if self.client_address else "",
                "role": role or "-",
                "tenant": tenant_id or "-",
                "type": type_ or "-",
                "status": status,
                "ok": bool(ok),
                "ms": round((time.perf_counter() - t0) * 1000, 1),
            })

        def _health_payload(self) -> dict:
            info = {"ok": True, "protocol": "roach/1", "version": ROACH_VERSION,
                    "transport": "http",
                    "etoken": dict(getattr(core, "_etoken", {}))}
            try:
                hello = core.handle({"v": P.VERSION, "id": "health",
                                     "type": P.HELLO, "payload": {}})
                if hello.get("ok") and isinstance(hello.get("payload"), dict):
                    info["hardware"] = hello["payload"]
                    if "license" in hello["payload"]:
                        info["license"] = hello["payload"]["license"]
            except Exception:
                pass
            try:
                t2 = getattr(core, "_temp2", None)
                if t2 is not None and hasattr(t2, "free_remaining"):
                    info["free_remaining"] = t2.free_remaining()
            except Exception:
                pass
            return info

        def _log_denied(self, t0: float, type_: str | None, status: int,
                        role: str | None, tenant_id: str | None) -> None:
            self._record(t0, type_, status, False, role, tenant_id)

        # ---------------- GET ----------------
        def do_GET(self):
            self._rid = secrets.token_hex(8)
            t0 = time.perf_counter()
            path = self.path.split("?")[0]
            if path == "/ui":
                self._send_bytes(200, "text/html; charset=utf-8",
                                 _UI_HTML.encode("utf-8"),
                                 {"Content-Security-Policy": CSP_UI,
                                  "X-Frame-Options": "DENY",
                                  "Referrer-Policy": "no-referrer"})
                return
            if path == "/ui/roach-symbol.png":
                asset = (Path(__file__).resolve().parents[1] / "web" /
                         "assets" / "roach-symbol.png")
                if asset.is_file():
                    self._send_bytes(200, "image/png", asset.read_bytes(),
                                     {"Content-Security-Policy": CSP_UI})
                else:
                    self._send_json(404, {"ok": False, "error": "asset ausente"})
                return
            if path in ("/health", "/"):
                role, tenant, ok = self._identify()
                if not ok:
                    self._log_denied(t0, "HEALTH", 401, role, tenant.id if tenant else None)
                    self._send_json(401, {"ok": False, "error": "token invalido"},
                                    {"WWW-Authenticate": "Bearer"})
                    return
                self._record(t0, "HEALTH", 200, True, role, tenant.id if tenant else None)
                self._send_json(200, self._health_payload())
                return
            if path == "/metrics":
                role, tenant, ok = self._identify()
                if not ok:
                    self._log_denied(t0, "METRICS", 401, role, None)
                    self._send_json(401, {"ok": False, "error": "token invalido"},
                                    {"WWW-Authenticate": "Bearer"})
                    return
                if role != "admin":
                    self._log_denied(t0, "METRICS", 403, role, tenant.id if tenant else None)
                    self._send_json(403, {"ok": False,
                                          "error": "metricas exigem chave de admin"})
                    return
                lic = getattr(core, "_license", None)
                out = {"ok": True, "version": ROACH_VERSION,
                       "gateway": stats.snapshot(),
                       "tenants_active": len(tenant_store.list())}
                if lic is not None and hasattr(lic, "public_dict"):
                    out["license"] = lic.public_dict()
                self._record(t0, "METRICS", 200, True, role, None)
                self._send_json(200, out)
                return
            self._send_json(404, {"ok": False, "error": "rota desconhecida"})

        # ---------------- POST ----------------
        def do_POST(self):
            self._rid = secrets.token_hex(8)
            t0 = time.perf_counter()
            path = self.path.split("?")[0]
            if path == "/shutdown":
                role, tenant, ok = self._identify()
                if not ok:
                    self._log_denied(t0, "SHUTDOWN", 401, role, None)
                    self._send_json(401, {"ok": False, "error": "token invalido"})
                    return
                if role != "admin":
                    self._log_denied(t0, "SHUTDOWN", 403, role, tenant.id if tenant else None)
                    self._send_json(403, {"ok": False,
                                          "error": "encerrar exige chave de admin"})
                    return
                if self.headers.get("X-Roach-Shutdown") != "1":
                    self._log_denied(t0, "SHUTDOWN", 403, role, None)
                    self._send_json(403, {"ok": False,
                                          "error": "cabecalho X-Roach-Shutdown ausente"})
                    return
                self._record(t0, "SHUTDOWN", 200, True, role, None)
                self._send_json(200, {"ok": True, "stopping": True})
                self.close_connection = True
                timer = threading.Timer(0.25, lambda: os._exit(0))
                timer.daemon = True
                timer.start()
                return
            if path not in ("/roach/1", "/roach"):
                self._send_json(404, {"ok": False, "error": "rota desconhecida"})
                return

            role, tenant, ok = self._identify()
            tenant_id = tenant.id if tenant else None
            if not ok:
                self._log_denied(t0, None, 401, role, None)
                self._send_json(401, {"ok": False, "error": "token invalido"},
                                {"WWW-Authenticate": "Bearer"})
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
                self._log_denied(t0, None, 413, role, tenant_id)
                self._send_json(413, {"ok": False, "error": "corpo excede o limite"})
                return
            if not _INFLIGHT.acquire(blocking=False):
                self.close_connection = True
                self._log_denied(t0, None, 429, role, tenant_id)
                self._send_json_retry()
                return
            try:
                msg = P.decode(self.rfile.read(length).decode("utf-8"))
            except Exception as e:
                _INFLIGHT.release()
                self._log_denied(t0, None, 400, role, tenant_id)
                self._send_json(400, {"ok": False, "error": f"mensagem invalida: {e}"})
                return

            type_ = msg.get("type")
            payload = msg.get("payload") or {}

            # RBAC: cliente/tenant nao executa operacao administrativa.
            if role != "admin" and type_ not in CLIENT_TYPES:
                _INFLIGHT.release()
                self._log_denied(t0, type_, 403, role, tenant_id)
                self._send_json(403, {"ok": False,
                                      "error": f"permissao insuficiente: {type_} exige "
                                               f"chave de admin"})
                return

            # register_models remoto: exige allowlist de raizes no servidor.
            if type_ == P.CONFIG and payload.get("register_models"):
                if not os.environ.get("ROACH_MODEL_ROOTS", "").strip():
                    _INFLIGHT.release()
                    self._log_denied(t0, type_, 400, role, tenant_id)
                    self._send_json(400, {"ok": False,
                                          "error": "register_models exige ROACH_MODEL_ROOTS "
                                                   "definido no servidor"})
                    return

            # Cota diaria por tenant (inferencia/embed/pesquisa contam).
            if role == "client" and type_ in BILLABLE_TYPES:
                allowed, used = usage.consume(tenant.id, tenant.daily_requests)
                if not allowed:
                    _INFLIGHT.release()
                    err = (f"cota diaria do tenant {tenant.id} atingida "
                           f"({tenant.daily_requests} pedidos/dia)")
                    resp = {"v": P.VERSION, "id": msg.get("id"), "type": P.RESPONSE,
                            "ok": False, "payload": {"error": err, "tenant": tenant.id,
                                                     "used": used}}
                    self._record(t0, type_, "quota", False, role, tenant_id)
                    self._send_json(200, resp)
                    return

            stream = "stream=1" in self.path
            if not stream:
                try:
                    resp = core.handle(msg)
                finally:
                    _INFLIGHT.release()
                self._record(t0, type_, 200, bool(resp.get("ok")), role, tenant_id)
                self._send_json(200, resp)
                return
            # Streaming NDJSON: TOKENs saem conforme o nucleo emite.
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("Transfer-Encoding", "chunked")
            self._base_headers()
            self.end_headers()

            def emit(piece, model_id=None, kind="content"):
                line = (json.dumps({"v": P.VERSION, "id": msg.get("id"),
                                    "type": P.TOKEN,
                                    "payload": {"text": piece,
                                                "model_id": model_id,
                                                "kind": kind}},
                                   ensure_ascii=False) + "\n").encode()
                with _WRITE_LOCK:
                    self.wfile.write(b"%x\r\n%s\r\n" % (len(line), line))
                    self.wfile.flush()

            try:
                resp = core.handle(msg, emit_token=emit)
            finally:
                _INFLIGHT.release()
            line = (json.dumps(resp, ensure_ascii=False) + "\n").encode()
            with _WRITE_LOCK:
                self.wfile.write(b"%x\r\n%s\r\n0\r\n\r\n" % (len(line), line))
                self.wfile.flush()
            self._record(t0, type_, 200, bool(resp.get("ok")), role, tenant_id)

    return Handler


class _QuietServer(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        # Cliente fechou a conexao (navegador, timeout): nao poluir o console.
        pass


def serve(core, host: str = "127.0.0.1", port: int = 8799,
          token: str | None = None, tls_cert: str | None = None,
          tls_key: str | None = None, admin_token: str | None = None,
          tenant_store=None, usage=None, log_path=None,
          behind_tls_proxy: bool = False) -> ThreadingHTTPServer:
    admin_token = admin_token or token
    if tenant_store is None:
        tenant_store = TenantStore()
    if not _is_loopback(host):
        if not admin_token:
            raise ValueError("bind externo exige token de admin (ROACH_ADMIN_TOKEN/ROACH_CLOUD_TOKEN)")
        lic = getattr(core, "_license", None)
        if lic is None or not (lic.active and lic.server_allowed):
            raise ValueError("bind externo exige licenca Roach Servidor/Nuvem valida "
                             "(server_allowed)")
        if not ((tls_cert and tls_key) or behind_tls_proxy):
            raise ValueError("bind externo exige TLS (--tls-cert/--tls-key) ou "
                             "--behind-tls-proxy explicito")
    stats = GatewayStats(log_path=log_path)
    handler = make_handler(core, admin_token=admin_token, tenant_store=tenant_store,
                           usage=usage, stats=stats)
    server = _QuietServer((host, port), handler)
    if tls_cert or tls_key:
        if not (tls_cert and tls_key):
            raise ValueError("TLS exige --tls-cert e --tls-key juntos")
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(tls_cert, tls_key)
        server.socket = ctx.wrap_socket(server.socket, server_side=True)
    return server


_SERVER_CONFIG_KEYS = {
    "host", "port", "tls_cert", "tls_key", "behind_tls_proxy", "admin_token_env",
    "tenants_file", "usage_file", "license_path", "model_roots", "free_daily_limit",
    "web_enabled", "etoken", "log_path",
}


def _let_ativa(v) -> bool:
    return v is True or (isinstance(v, str) and v.strip().lower() in ("1", "true", "sim", "on"))


def _apply_server_config(cfg: dict) -> None:
    """Aplica configuracao JSON do servidor via ambiente (chaves conhecidas)."""
    if cfg.get("license_path"):
        os.environ["ROACH_LICENSE_PATH"] = str(cfg["license_path"])
    if cfg.get("model_roots"):
        roots = cfg["model_roots"]
        os.environ["ROACH_MODEL_ROOTS"] = (";".join(str(x) for x in roots)
                                           if isinstance(roots, list) else str(roots))
    if cfg.get("free_daily_limit") is not None:
        os.environ["ROACH_FREE_DAILY_LIMIT"] = str(int(cfg["free_daily_limit"]))
    if "web_enabled" in cfg:
        os.environ["ROACH_WEB"] = "1" if _let_ativa(cfg["web_enabled"]) else "0"
    if cfg.get("tenants_file"):
        os.environ["ROACH_TENANTS_FILE"] = str(cfg["tenants_file"])
    if cfg.get("usage_file"):
        os.environ["ROACH_TENANT_USAGE_FILE"] = str(cfg["usage_file"])
    et = cfg.get("etoken")
    if isinstance(et, dict):
        if "enabled" in et:
            os.environ["ROACH_ETOKEN"] = "1" if _let_ativa(et["enabled"]) else "0"
        if "shadow" in et:
            os.environ["ROACH_ETOKEN_SHADOW"] = "1" if _let_ativa(et["shadow"]) else "0"


def _extract_config_arg(argv: list[str]) -> str | None:
    for i, arg in enumerate(argv):
        if arg == "--config" and i + 1 < len(argv):
            return argv[i + 1]
        if arg.startswith("--config="):
            return arg.split("=", 1)[1]
    return None


def main(argv: list[str] | None = None) -> int:
    argv = list(argv if argv is not None else [])
    cfg: dict = {}
    cfg_path = _extract_config_arg(argv)
    if cfg_path:
        try:
            raw = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        except Exception as e:
            raise SystemExit(f"config do servidor invalida ({cfg_path}): {e}")
        if not isinstance(raw, dict):
            raise SystemExit("config do servidor deve ser um objeto JSON")
        unknown = sorted(set(raw) - _SERVER_CONFIG_KEYS)
        if unknown:
            raise SystemExit(f"chaves desconhecidas na config: {', '.join(unknown)}")
        cfg = raw
        _apply_server_config(cfg)

    ap = argparse.ArgumentParser(prog="roach-cloud",
                                 description="Gateway HTTP do nucleo Roach (braco nuvem)")
    ap.add_argument("--config", default=None, help="arquivo JSON de configuracao do servidor")
    ap.add_argument("--host", default=str(cfg.get("host", "127.0.0.1")))
    ap.add_argument("--port", type=int, default=int(cfg.get("port", 8799)))
    ap.add_argument("--token-env", default=None,
                    help="variavel de ambiente com o Bearer de admin (compatibilidade)")
    ap.add_argument("--admin-token-env", default=str(cfg.get("admin_token_env", "ROACH_ADMIN_TOKEN")),
                    help="variavel de ambiente com o token de admin "
                         "(padrao ROACH_ADMIN_TOKEN; aceita ROACH_CLOUD_TOKEN como fallback)")
    ap.add_argument("--tenants-file", default=cfg.get("tenants_file"))
    ap.add_argument("--usage-file", default=cfg.get("usage_file"))
    ap.add_argument("--license-path", default=cfg.get("license_path"))
    ap.add_argument("--log-path", default=cfg.get("log_path"))
    ap.add_argument("--tls-cert", default=cfg.get("tls_cert"))
    ap.add_argument("--tls-key", default=cfg.get("tls_key"))
    ap.add_argument("--behind-tls-proxy", action="store_true",
                    default=_let_ativa(cfg.get("behind_tls_proxy", False)),
                    help="declara que um proxy reverso termina TLS (bind externo)")
    args = ap.parse_args(argv)

    if args.license_path:
        os.environ["ROACH_LICENSE_PATH"] = str(args.license_path)
    if args.tenants_file:
        os.environ["ROACH_TENANTS_FILE"] = str(args.tenants_file)
    if args.usage_file:
        os.environ["ROACH_TENANT_USAGE_FILE"] = str(args.usage_file)

    from .core import RoachCore
    core = RoachCore()
    if args.token_env:
        token = os.environ.get(args.token_env) or None
    else:
        token = (os.environ.get(args.admin_token_env)
                 or os.environ.get("ROACH_CLOUD_TOKEN") or None)
    if not _is_loopback(args.host):
        if not token:
            raise SystemExit("bind externo exige token de admin: defina ROACH_ADMIN_TOKEN")
        lic = core._license
        if not (lic.active and lic.server_allowed):
            raise SystemExit("bind externo exige licenca Roach Servidor/Nuvem valida "
                             "(server_allowed); plano atual: " + lic.plan)
        if not ((args.tls_cert and args.tls_key) or args.behind_tls_proxy):
            raise SystemExit("bind externo exige --tls-cert/--tls-key ou --behind-tls-proxy")
    tenant_store = TenantStore(args.tenants_file)
    usage = TenantUsage(args.usage_file)
    server = serve(core, host=args.host, port=args.port, token=token,
                   tls_cert=args.tls_cert, tls_key=args.tls_key,
                   tenant_store=tenant_store, usage=usage, log_path=args.log_path,
                   behind_tls_proxy=args.behind_tls_proxy)
    scheme = "https" if args.tls_cert else "http"
    mode = "admin+tenants" if (token and tenant_store.has_any()) else (
        "admin" if token else ("tenants" if tenant_store.has_any() else "aberto(local)"))
    print(f"[roach-cloud] v{ROACH_VERSION} {scheme}://{args.host}:{args.port}/roach/1 "
          f"auth={mode} licenca={core._license.plan} "
          f"tenant={core._license.tenant or '-'}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
