"""Produto Roach: licenca offline, tenants/quotas, papeis no gateway e e-token sombra."""
import http.client
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import etoken, licensing as L            # noqa: E402
from stark_ai.roach import protocol as P                     # noqa: E402
from stark_ai.roach.cloud import _apply_server_config, serve  # noqa: E402
from stark_ai.roach.core import (RoachCore, _free_daily_limit_env)  # noqa: E402
from stark_ai.roach.policy import sanitize_config            # noqa: E402
from stark_ai.roach.temp2 import Temp2                       # noqa: E402
from stark_ai.roach.tenants import TenantError, TenantStore, TenantUsage  # noqa: E402
from stark_ai.roach.transport import HttpTransport           # noqa: E402

SEED = bytes.fromhex("11" * 32)
PUB = L.ed25519_public_key(SEED)


def _license(plan="server", tenant="cliente-a", exp_delta=3600, daily=None):
    exp = None if exp_delta is None else int(time.time()) + exp_delta
    return L.issue_license(SEED, tenant=tenant, plan=plan, expires_at=exp,
                           daily_requests=daily)


class TestEd25519ELicenca(unittest.TestCase):
    def test_vetor_rfc8032(self):
        seed = bytes.fromhex(
            "9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
        self.assertEqual(L.ed25519_public_key(seed).hex(),
                         "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a")
        self.assertEqual(L.ed25519_sign(seed, b"").hex(),
                         "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
                         "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b")

    def test_emite_valida_e_rejeita_adulterada(self):
        tok = _license("server_support", exp_delta=3600, daily=500)
        st = L.load_license(token=tok, public_key_hex=PUB.hex())
        self.assertTrue(st.active)
        self.assertEqual(st.plan, "server_support")
        self.assertTrue(st.server_allowed)
        self.assertTrue(st.support_24h)
        self.assertEqual(st.daily_limit, 500)
        self.assertEqual(st.tenant, "cliente-a")
        # payload alterado -> assinatura invalida -> cai no gratuito
        parts = tok.split(".")
        bad = parts[0] + "." + parts[1][:-2] + "AA" + "." + parts[2]
        st_bad = L.load_license(token=bad, public_key_hex=PUB.hex())
        self.assertFalse(st_bad.active)
        self.assertIn("invalida", st_bad.reason)
        # chave publica errada -> rejeita
        other = L.ed25519_public_key(b"2" * 32)
        self.assertFalse(L.load_license(token=tok, public_key_hex=other.hex()).active)

    def test_expira_e_volta_ao_gratuito(self):
        tok = _license("server", exp_delta=3600)
        st = L.load_license(token=tok, public_key_hex=PUB.hex(),
                            now=int(time.time()) + 7200)
        self.assertFalse(st.active)
        self.assertIn("expirada", st.reason)
        self.assertEqual(st.plan, "free")
        self.assertEqual(st.daily_limit, 200)

    def test_planos_e_regras(self):
        web = L.load_license(token=_license("web", exp_delta=None),
                             public_key_hex=PUB.hex())
        self.assertTrue(web.active)
        self.assertFalse(web.server_allowed)
        with self.assertRaises(L.LicenseError):
            L.issue_license(SEED, tenant="x1", plan="server", expires_at=None)
        with self.assertRaises(L.LicenseError):
            L.issue_license(SEED, tenant="X MAIUSCULO", plan="web")
        with self.assertRaises(L.LicenseError):
            L.issue_license(SEED, tenant="x1", plan="inexistente")

    def test_gratuito_nao_e_liberado_por_ambiente(self):
        with patch.dict(os.environ, {"ROACH_FREE_DAILY_LIMIT": "0"}), \
                patch.dict(os.environ, {"ROACH_LICENSE_PATH": "X:/nao-existe.txt"}):
            st = L.load_license()
            self.assertFalse(st.active)
            self.assertEqual(st.daily_limit, 200)
            self.assertEqual(st.public_dict()["daily_limit"], 200)
        with patch.dict(os.environ, {"ROACH_FREE_DAILY_LIMIT": "-5"}):
            self.assertEqual(L._free_daily_limit(), 200)
        with patch.dict(os.environ, {"ROACH_FREE_DAILY_LIMIT": "50"}):
            self.assertEqual(L._free_daily_limit(), 50)

    def test_install_grava_e_load_por_arquivo(self):
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td) / "lic" / "roach-license.txt"
            tok = _license("web", exp_delta=None)
            out = L.install_license(tok, path=dst, public_key_hex=PUB.hex())
            self.assertEqual(out, dst)
            st = L.load_license(path=dst, public_key_hex=PUB.hex())
            self.assertTrue(st.active)
            self.assertEqual(st.plan, "web")
            with self.assertRaises(L.LicenseError):
                L.install_license("STARK1.lixo.lixo", path=dst, public_key_hex=PUB.hex())


class TestLicencaNoNucleo(unittest.TestCase):
    def _core(self, td):
        with patch.dict(os.environ, {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")},
                        clear=False):
            return RoachCore(Hardware("fake", 8, 16.0, None, None, False))

    def test_sem_licenca_usa_gratuito_e_env_zero_nao_libera(self):
        with patch.dict(os.environ, {"ROACH_FREE_DAILY_LIMIT": "0"}):
            self.assertEqual(_free_daily_limit_env(), 200)
        with patch.dict(os.environ, {"ROACH_FREE_DAILY_LIMIT": "37"}):
            self.assertEqual(_free_daily_limit_env(), 37)
        with tempfile.TemporaryDirectory() as td:
            core = self._core(td)
            self.assertFalse(core._license.active)
            self.assertEqual(core._temp2.free_daily_limit, 200)

    def test_licenca_ativa_muda_limite_e_mensagem(self):
        with tempfile.TemporaryDirectory() as td:
            core = self._core(td)
            tok = _license("server", exp_delta=3600, daily=2)
            state = core.reload_license(token=tok, public_key_hex=PUB.hex())
            self.assertTrue(state["active"])
            self.assertEqual(state["plan"], "server")
            self.assertEqual(core._temp2.free_daily_limit, 2)
            self.assertIn("Roach Servidor", core._quota_message())
            # plano sem teto diario -> ilimitado
            tok2 = _license("web", exp_delta=None)
            core.reload_license(token=tok2, public_key_hex=PUB.hex())
            self.assertEqual(core._temp2.free_daily_limit, 0)
            self.assertIsNone(core._quota_message())
            self.assertIsNone(core._temp2.free_remaining())
            # licenca invalida volta ao gratuito com o limite base
            core.reload_license(token="lixo", public_key_hex=PUB.hex())
            self.assertFalse(core._license.active)
            self.assertEqual(core._temp2.free_daily_limit, 200)


class TestTenants(unittest.TestCase):
    def test_crud_chave_por_hash_e_revogacao(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "tenants.json"
            store = TenantStore(path)
            t, key = store.add("time-a", name="Time A", plan="server", daily_requests=10)
            self.assertTrue(key.startswith("rk_time-a_"))
            raw = path.read_text(encoding="utf-8")
            self.assertNotIn(key, raw)          # segredo nunca em claro no disco
            self.assertIn("key_sha256", raw)
            self.assertEqual(store.verify(key).id, "time-a")
            self.assertIsNone(store.verify("rk_time-a_errado"))
            with self.assertRaises(TenantError):
                store.add("time-a")
            with self.assertRaises(TenantError):
                store.add("Invalido!")
            with self.assertRaises(TenantError):
                store.add("time-b", plan="x")
            self.assertTrue(store.set_daily_limit("time-a", 3))
            self.assertEqual(TenantStore(path).verify(key).daily_requests, 3)
            self.assertTrue(store.revoke("time-a"))
            self.assertIsNone(store.verify(key))
            self.assertFalse(store.revoke("time-a"))
            self.assertTrue(store.has_any())
            self.assertEqual(store.list(), [])

    def test_quota_persistida_e_ilimitada(self):
        with tempfile.TemporaryDirectory() as td:
            upath = Path(td) / "usage.json"
            u = TenantUsage(upath)
            self.assertEqual(u.consume("a", 2), (True, 1))
            self.assertEqual(u.consume("a", 2), (True, 2))
            self.assertEqual(u.consume("a", 2), (False, 2))
            self.assertEqual(u.consume("a", 2), (False, 2))
            self.assertEqual(u.consume("b", 0), (True, 1))
            self.assertEqual(u.consume("b", 0), (True, 2))
            # reinicio do gateway mantem contadores
            u2 = TenantUsage(upath)
            self.assertEqual(u2.consume("a", 2), (False, 2))
            snap = u2.snapshot()
            self.assertEqual(snap["daily"]["a"], 2)
            self.assertEqual(snap["daily"]["b"], 2)


class _FakeChat:
    def __init__(self):
        self.messages = None

    def chat_stream_events(self, messages, **kw):
        self.messages = messages
        yield "content", "ok"

    def stop(self):
        pass


class TestETokenShadow(unittest.TestCase):
    def test_sanitize_config_aceita_shadow(self):
        clean = sanitize_config({"etoken": {"enabled": True, "shadow": True}})
        self.assertTrue(clean["etoken"]["shadow"])
        self.assertTrue(clean["etoken"]["enabled"])

    def test_shadow_mede_sem_alterar_trafego_e_depois_aplica(self):
        msgs = []
        for i in range(3):
            msgs.append({"role": "user",
                         "content": f"contexto antigo numero {i}. " * 50})
            msgs.append({"role": "assistant", "content": "resposta antiga. " * 50})
        msgs.append({"role": "user", "content": "Qual o proximo passo do plano?"})
        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}):
            core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
            core._temp2 = Temp2(log_dir=Path(td) / "logs", free_daily_limit=200)
            srv = _FakeChat()
            core._ensure_server = lambda mid, embedding=False: (srv, [])
            core.handle({"v": 1, "id": 1, "type": "CONFIG", "payload": {
                "etoken": {"shadow": True, "enabled": True,
                           "input_budget_tokens": 500, "keep_recent": 1}}})
            r1 = core.handle({"v": 1, "id": 2, "type": "INFER", "payload": {
                "messages": msgs, "model_id": "fast-1.5b", "think": False,
                "max_tokens": 16}}, emit_token=lambda *a: None)
            self.assertTrue(r1["ok"])
            self.assertTrue(r1["payload"]["etoken"]["shadow"])
            self.assertFalse(r1["payload"]["etoken"]["applied"])
            self.assertGreater(r1["payload"]["etoken"]["saved_pct"], 0)
            # trafego enviado ao modelo ficou intacto no modo sombra
            self.assertEqual(srv.messages, msgs)
            st = core.handle({"v": 1, "id": 3, "type": "STATUS", "payload": {}})
            shadow = st["payload"]["etoken_shadow"]
            self.assertEqual(shadow["requests"], 1)
            self.assertGreater(shadow["saved_tokens"], 0)
            self.assertGreater(shadow["saved_pct"], 0)
            # desliga sombra e liga de verdade: agora comprime
            core.handle({"v": 1, "id": 4, "type": "CONFIG", "payload": {
                "etoken": {"shadow": False, "enabled": True,
                           "input_budget_tokens": 500, "keep_recent": 1}}})
            r2 = core.handle({"v": 1, "id": 5, "type": "INFER", "payload": {
                "messages": msgs, "model_id": "fast-1.5b", "think": False,
                "max_tokens": 16}}, emit_token=lambda *a: None)
            self.assertTrue(r2["ok"])
            self.assertFalse(r2["payload"]["etoken"]["shadow"])
            self.assertTrue(r2["payload"]["etoken"]["applied"])
            self.assertLess(etoken.total_tokens(srv.messages), etoken.total_tokens(msgs))


class TestGatewayProduto(unittest.TestCase):
    def _ctx(self, admin="adm-segredo", tenant_limit=1):
        td = tempfile.TemporaryDirectory()
        self.addCleanup(td.cleanup)
        base = Path(td.name)
        store = TenantStore(base / "tenants.json")
        tenant, client_key = store.add("time-a", plan="server", daily_requests=tenant_limit)
        usage = TenantUsage(base / "usage.json")
        with patch.dict(os.environ, {"ROACH_LICENSE_PATH": str(base / "sem.txt")}):
            core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        core._temp2 = Temp2(log_dir=base / "logs", free_daily_limit=200)
        # garante que register_models nao vaza entre testes
        self._env = patch.dict(os.environ, {}, clear=False)
        self._env.start()
        self.addCleanup(self._env.stop)
        os.environ.pop("ROACH_MODEL_ROOTS", None)
        server = serve(core, host="127.0.0.1", port=0, admin_token=admin,
                       tenant_store=store, usage=usage,
                       log_path=base / "gateway.jsonl")
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return core, f"http://127.0.0.1:{port}", admin, client_key, base, store, usage

    def _post(self, url, body, token=None, path="/roach/1", headers=None):
        host, port = url.split("://", 1)[1].split(":")
        h = {"Content-Type": "application/json"}
        if token:
            h["Authorization"] = f"Bearer {token}"
        h.update(headers or {})
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        try:
            conn.request("POST", path, body=json.dumps(body).encode(), headers=h)
            resp = conn.getresponse()
            raw = resp.read().decode("utf-8")
            return resp.status, resp, raw
        finally:
            conn.close()

    def _get(self, url, path, token=None):
        host, port = url.split("://", 1)[1].split(":")
        h = {}
        if token:
            h["Authorization"] = f"Bearer {token}"
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        try:
            conn.request("GET", path, headers=h)
            resp = conn.getresponse()
            raw = resp.read()
            return resp.status, resp, raw
        finally:
            conn.close()

    def test_papeis_admin_cliente_e_401(self):
        core, url, admin, client_key, base, store, usage = self._ctx()
        # sem token / token invalido -> 401
        st, _, _ = self._post(url, {"v": 1, "id": 1, "type": "STATUS", "payload": {}})
        self.assertEqual(st, 401)
        st, _, _ = self._post(url, {"v": 1, "id": 1, "type": "STATUS", "payload": {}},
                              token="errado")
        self.assertEqual(st, 401)
        # cliente: STATUS ok; CONFIG/SHUTDOWN/DIAGNOSE negados (403)
        st, _, raw = self._post(url, {"v": 1, "id": 2, "type": "STATUS", "payload": {}},
                                token=client_key)
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["ok"])
        for typ, payload in (("CONFIG", {"etoken": {"enabled": False}}),
                             ("DIAGNOSE", {}),
                             ("SHUTDOWN", {})):
            st, _, raw = self._post(url, {"v": 1, "id": 3, "type": typ,
                                          "payload": payload}, token=client_key)
            self.assertEqual(st, 403, (typ, raw))
        st, _, _ = self._post(url, {}, token=client_key, path="/shutdown",
                              headers={"X-Roach-Shutdown": "1"})
        self.assertEqual(st, 403)
        # admin: CONFIG e DIAGNOSE ok
        st, _, raw = self._post(url, {"v": 1, "id": 4, "type": "CONFIG",
                                      "payload": {"etoken": {"enabled": False}}},
                                token=admin)
        self.assertEqual(st, 200)
        self.assertTrue(json.loads(raw)["ok"])
        st, _, raw = self._post(url, {"v": 1, "id": 5, "type": "DIAGNOSE", "payload": {}},
                                token=admin)
        self.assertEqual(st, 200)
        self.assertIn("findings", json.loads(raw)["payload"])
        # status final do admin tambem
        st, _, raw = self._post(url, {"v": 1, "id": 6, "type": "STATUS", "payload": {}},
                                token=admin)
        self.assertTrue(json.loads(raw)["ok"])
        # logs/metricas registrados
        st, _, raw = self._get(url, "/metrics", token=admin)
        self.assertEqual(st, 200)
        metrics = json.loads(raw)
        self.assertGreater(metrics["gateway"]["requests"], 3)
        self.assertGreaterEqual(metrics["gateway"]["by_status"].get("403", 0), 4)
        self.assertTrue((base / "gateway.jsonl").is_file())
        self.assertIn('"tenant": "time-a"', (base / "gateway.jsonl").read_text("utf-8"))
        # cliente nao acessa metricas
        st, _, _ = self._get(url, "/metrics", token=client_key)
        self.assertEqual(st, 403)

    def test_cota_diaria_por_tenant(self):
        core, url, admin, client_key, base, store, usage = self._ctx(tenant_limit=1)
        # STATUS/HELLO nao consomem cota
        for _ in range(3):
            st, _, raw = self._post(url, {"v": 1, "id": 1, "type": "STATUS",
                                          "payload": {}}, token=client_key)
            self.assertEqual(st, 200)
        self.assertEqual(usage.snapshot()["daily"].get("time-a", 0), 0)
        # primeira inferencia (falha de modelo) consome a cota
        st, _, raw = self._post(url, {"v": 1, "id": 2, "type": "INFER", "payload": {
            "prompt": "oi", "model_id": "nao-existe"}}, token=client_key)
        r1 = json.loads(raw)
        self.assertEqual(st, 200)
        self.assertFalse(r1["ok"])
        self.assertNotIn("cota diaria", r1["payload"]["error"])
        self.assertEqual(usage.snapshot()["daily"]["time-a"], 1)
        # segunda e bloqueada pela cota do tenant
        st, _, raw = self._post(url, {"v": 1, "id": 3, "type": "INFER", "payload": {
            "prompt": "oi", "model_id": "nao-existe"}}, token=client_key)
        r2 = json.loads(raw)
        self.assertFalse(r2["ok"])
        self.assertIn("cota diaria do tenant time-a", r2["payload"]["error"])
        # admin nao tem cota de tenant
        st, _, raw = self._post(url, {"v": 1, "id": 4, "type": "INFER", "payload": {
            "prompt": "oi", "model_id": "nao-existe"}}, token=admin)
        self.assertFalse(json.loads(raw)["ok"])
        self.assertNotIn("cota diaria", json.loads(raw)["payload"]["error"])
        # persistiu em disco
        self.assertEqual(TenantUsage(base / "usage.json").snapshot()["daily"]["time-a"], 1)

    def test_register_models_exige_roots_e_ui_com_token(self):
        core, url, admin, client_key, base, store, usage = self._ctx()
        fake = base / "modelo-teste.gguf"
        fake.write_bytes(b"GGUF")
        body = {"v": 1, "id": 1, "type": "CONFIG", "payload": {"register_models": [
            {"id": "remoto-teste", "path": str(fake), "vram_gb": 2.0}]}}
        st, _, raw = self._post(url, body, token=admin)
        self.assertEqual(st, 400)
        self.assertIn("ROACH_MODEL_ROOTS", raw)
        from stark_ai.models import REGISTRY
        self.addCleanup(lambda: REGISTRY.pop("remoto-teste", None))
        with patch.dict(os.environ, {"ROACH_MODEL_ROOTS": str(base)}):
            st, _, raw = self._post(url, body, token=admin)
        self.assertEqual(st, 200, raw)
        self.assertEqual(json.loads(raw)["payload"]["registered_models"], ["remoto-teste"])
        # /health com token: inclui licenca; UI com CSP e campo de token
        st, resp, raw = self._get(url, "/health", token=client_key)
        self.assertEqual(st, 200)
        health = json.loads(raw)
        self.assertIn("license", health)
        self.assertIn("etoken", health)
        self.assertFalse(health["license"]["active"])
        self.assertEqual(self._get(url, "/health")[0], 401)
        st, resp, raw = self._get(url, "/ui")
        self.assertEqual(st, 200)
        self.assertIn("default-src", resp.getheader("Content-Security-Policy") or "")
        self.assertEqual(resp.getheader("X-Content-Type-Options"), "nosniff")
        html = raw.decode("utf-8")
        self.assertIn("Authorization", html)
        self.assertIn("id=\"tok\"", html)

    def test_bind_externo_exige_token_licenca_e_tls(self):
        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}):
            core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
            store = TenantStore(Path(td) / "t.json")
            usage = TenantUsage(Path(td) / "u.json")
            with self.assertRaises(ValueError):
                serve(core, host="0.0.0.0", port=0, tenant_store=store, usage=usage)
            with self.assertRaises(ValueError):
                serve(core, host="0.0.0.0", port=0, admin_token="adm",
                      tenant_store=store, usage=usage)
            # servidor licenciado + tls/proxy declarado ainda exige token/licenca ok
            tok = _license("server", exp_delta=3600)
            core.reload_license(token=tok, public_key_hex=PUB.hex())
            with self.assertRaises(ValueError):
                serve(core, host="0.0.0.0", port=0, admin_token="adm",
                      tenant_store=store, usage=usage)  # falta TLS/proxy

    def test_updater_manifesto_assinado_e_rollback(self):
        import hashlib
        import zipfile
        from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
        from stark_ai.roach import updater as U

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            release = base / "release"
            (release / "src" / "stark_ai" / "roach").mkdir(parents=True)
            (release / "src" / "stark_ai" / "roach" / "cloud.py").write_text("# v2\n")
            (release / "marca.txt").write_text("v2")
            zpath = base / "pkg-1.0.1.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                for p in release.rglob("*"):
                    if p.is_file():
                        zf.write(p, p.relative_to(release).as_posix())
            digest = hashlib.sha256(zpath.read_bytes()).hexdigest()
            srv_dir = base / "srv"
            srv_dir.mkdir()
            (srv_dir / "pkg-1.0.1.zip").write_bytes(zpath.read_bytes())
            srv = ThreadingHTTPServer(("127.0.0.1", 0), SimpleHTTPRequestHandler)
            # handler simples servindo srv_dir independente do cwd
            handler = type("H", (SimpleHTTPRequestHandler,), {
                "log_message": lambda *a, **k: None,
                "translate_path": lambda self, path: str(
                    srv_dir / path.lstrip("/").split("?")[0])})
            srv.RequestHandlerClass = handler
            port = srv.server_address[1]
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            self.addCleanup(srv.server_close)
            self.addCleanup(srv.shutdown)
            url = f"http://127.0.0.1:{port}/pkg-1.0.1.zip"
            tok = U.sign_release_token(SEED, "1.0.1", url, digest, "teste")
            (srv_dir / "manifest.txt").write_text(tok)
            manifest_url = f"http://127.0.0.1:{port}/manifest.txt"
            m = U.verify_release_token(tok, public_key_hex=PUB.hex())
            self.assertEqual(m["version"], "1.0.1")
            self.assertEqual(m["sha256"], digest)
            # assinatura errada / url insegura / hash errado sao recusados
            with self.assertRaises(U.UpdateError):
                U.verify_release_token(tok[:-4] + "AAAA", public_key_hex=PUB.hex())
            with self.assertRaises(U.UpdateError):
                U.sign_release_token(SEED, "1.0.1", "http://exemplo.com/x.zip", digest)
            with self.assertRaises(U.UpdateError):
                U.apply_release(m, b"nao-e-o-zip", base / "app")
            # aplica e depois faz rollback
            target = base / "app"
            (target / "src" / "stark_ai" / "roach").mkdir(parents=True)
            (target / "src" / "stark_ai" / "roach" / "cloud.py").write_text("# v1\n")
            (target / "marca.txt").write_text("v1")
            out = U.apply_from_manifest(manifest_url, target, public_key_hex=PUB.hex())
            self.assertTrue(out["ok"])
            self.assertEqual((target / "marca.txt").read_text(), "v2")
            self.assertTrue(Path(out["backup"]).is_dir())
            rb = U.rollback_release(target)
            self.assertTrue(rb["ok"])
            self.assertEqual((target / "marca.txt").read_text(), "v1")
            with self.assertRaises(U.UpdateError):
                U.rollback_release(target)  # sem backup restante
            with self.assertRaises(U.UpdateError):
                U.fetch_manifest("http://exemplo.com/manifest.txt",
                                 public_key_hex=PUB.hex())

    def test_config_do_servidor_aplica_ambiente(self):
        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {}, clear=False):
            for k in ("ROACH_MODEL_ROOTS", "ROACH_FREE_DAILY_LIMIT", "ROACH_WEB",
                      "ROACH_ETOKEN", "ROACH_ETOKEN_SHADOW", "ROACH_LICENSE_PATH",
                      "ROACH_TENANTS_FILE", "ROACH_TENANT_USAGE_FILE"):
                os.environ.pop(k, None)
            _apply_server_config({
                "model_roots": [td, str(Path(td) / "b")],
                "free_daily_limit": 50, "web_enabled": False,
                "etoken": {"enabled": True, "shadow": True},
                "license_path": str(Path(td) / "lic.txt"),
                "tenants_file": str(Path(td) / "tenants.json"),
                "usage_file": str(Path(td) / "usage.json"),
            })
            self.assertIn(td, os.environ["ROACH_MODEL_ROOTS"])
            self.assertIn(";", os.environ["ROACH_MODEL_ROOTS"])
            self.assertEqual(os.environ["ROACH_FREE_DAILY_LIMIT"], "50")
            self.assertEqual(os.environ["ROACH_WEB"], "0")
            self.assertEqual(os.environ["ROACH_ETOKEN"], "1")
            self.assertEqual(os.environ["ROACH_ETOKEN_SHADOW"], "1")
            self.assertEqual(os.environ["ROACH_LICENSE_PATH"], str(Path(td) / "lic.txt"))


class TestOperacaoMiuda(unittest.TestCase):
    def test_notify_rotaciona_log(self):
        from stark_ai.roach import notify as N
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "notifications.log"
            bus = N.NotificationBus(log_path=log)
            old = N.MAX_LOG_BYTES
            N.MAX_LOG_BYTES = 200
            try:
                for i in range(5):
                    bus.publish("info", "teste", "titulo", f"mensagem {i}")
            finally:
                N.MAX_LOG_BYTES = old
            self.assertTrue((Path(td) / "notifications.old.log").is_file())
            self.assertLess(log.stat().st_size, 2000)

    def test_launcher_health_aceita_401_como_vivo(self):
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        from stark_ai.roach.launcher_entry import _healthy

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(401)
                self.send_header("Content-Length", "0")
                self.end_headers()

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        self.assertTrue(_healthy(port, timeout=1.0))
        self.assertFalse(_healthy(1, timeout=0.2))


if __name__ == "__main__":
    unittest.main()
