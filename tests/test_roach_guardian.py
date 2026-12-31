"""Roach Guardian: auditoria estatica de seguranca + correcoes seguras."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import protocol as P                     # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402
from stark_ai.roach.guardian import (GuardianError, apply_safe_fixes,  # noqa: E402
                                     audit_file, audit_path, audit_text)
from stark_ai.roach.runtime import RoachRuntime              # noqa: E402

VULN = '''import hashlib, os, pickle, ssl, subprocess
API_KEY = "sk-live-supersecret123456"
password = "hunter2hunter2"
def busca(q):
    cur.execute(f"SELECT * FROM t WHERE nome = '{q}'")
    return pickle.loads(dados)
def chama(cmd):
    return subprocess.run(cmd, shell=True)
def conecta(url):
    r = requests.get(url, verify=False)
    ctx = ssl._create_unverified_context()
    h = hashlib.md5(senha.encode()).hexdigest()
    return r, ctx, h
app.run(host="0.0.0.0", debug=True)
eval(codigo)
os.system("ls " + nome)
chave = "-----BEGIN RSA PRIVATE KEY-----"
r2 = random.randint(0, 999999)
'''

CLEAN = '''import os
import subprocess
def busca(cur, nome):
    cur.execute("SELECT * FROM t WHERE nome = ?", (nome,))
def chama(cmd):
    return subprocess.run(cmd, shell=False)
def conecta(url):
    return requests.get(url, verify=True)
api_key = os.environ["MINHA_CHAVE"]
'''


class TestGuardianTexto(unittest.TestCase):
    def test_detecta_e_redige_segredos(self):
        findings = audit_text(VULN, label="vuln.py")
        rules = {f["rule"] for f in findings}
        self.assertTrue({"verify-false", "unverified-ssl", "hardcoded-secret",
                         "known-token", "eval-exec", "pickle-load", "os-system",
                         "sql-injection", "shell-true", "weak-hash", "debug-true",
                         "bind-all", "weak-random"} <= rules)
        crit = [f for f in findings if f["level"] == "crit"]
        self.assertGreaterEqual(len(crit), 7)
        blob = json.dumps(findings, ensure_ascii=False)
        # o segredo NUNCA aparece nos achados
        self.assertNotIn("supersecret123456", blob)
        self.assertNotIn("hunter2hunter2", blob)
        for f in findings:
            self.assertIn("line", f)
            self.assertIn("message", f)
            self.assertIn("snippet", f)

    def test_codigo_limpo_sem_achados(self):
        self.assertEqual(audit_text(CLEAN), [])

    def test_placeholder_nao_e_segredo(self):
        findings = audit_text('api_key = "your-api-key-here"\n')
        self.assertNotIn("hardcoded-secret", {f["rule"] for f in findings})

    def test_apply_safe_fixes_so_mecanicas(self):
        new, n = apply_safe_fixes(VULN)
        self.assertEqual(n, 3)  # verify, unverified, debug
        self.assertIn("verify=True", new)
        self.assertIn("create_default_context()", new)
        self.assertIn("debug=False", new)
        self.assertNotIn("verify=False", new)
        self.assertNotIn("_create_unverified_context", new)
        # perigosos continuam para correcao manual
        self.assertIn("shell=True", new)
        self.assertIn("pickle.loads", new)
        self.assertIn("eval(", new)
        # comentario documentando o padrao NAO e reescrito nem contado
        commented, n2 = apply_safe_fixes('# nao faca verify=False assim\nr = requests.get(u, verify=False)\n')
        self.assertEqual(n2, 1)
        self.assertIn('# nao faca verify=False assim', commented)
        self.assertIn('verify=True', commented)


class TestGuardianArquivos(unittest.TestCase):
    def test_arquivo_sem_apply_nao_toca(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "app.py"
            p.write_text(VULN, encoding="utf-8")
            r = audit_file(p)
            self.assertGreater(r["summary"]["crit"], 0)
            self.assertEqual(r["summary"]["fixed"], 0)
            self.assertEqual(p.read_text(encoding="utf-8"), VULN)

    def test_arquivo_com_apply_corrige_e_reaudita(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "app.py"
            p.write_text(VULN, encoding="utf-8")
            r = audit_file(p, apply_fixes=True)
            self.assertEqual(r["summary"]["fixed"], 3)
            text = p.read_text(encoding="utf-8")
            self.assertIn("verify=True", text)
            rules = {f["rule"] for f in r["findings"]}
            self.assertNotIn("verify-false", rules)
            self.assertNotIn("unverified-ssl", rules)
            self.assertNotIn("debug-true", rules)
            self.assertIn("shell-true", rules)  # manual continua apontado

    def test_pasta_ignora_venvs_e_limita(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "ok.py").write_text(CLEAN, encoding="utf-8")
            (base / "ruim.py").write_text(VULN, encoding="utf-8")
            skip = base / "node_modules"
            skip.mkdir()
            (skip / "lixo.py").write_text(VULN, encoding="utf-8")
            cache = base / "__pycache__"
            cache.mkdir()
            (cache / "lixo.py").write_text(VULN, encoding="utf-8")
            (base / "modelo.gguf").write_bytes(b"\x00\x01")
            r = audit_path(base)
            self.assertEqual(r["summary"]["files_audited"], 2)
            self.assertGreater(r["summary"]["crit"], 0)
            files = {f["file"] for f in r["findings"]}
            self.assertTrue(all("node_modules" not in f and "__pycache__" not in f
                                for f in files))

    def test_erros_legiveis(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(GuardianError):
                audit_path(Path(td) / "nao-existe.py")
            p = Path(td) / "modelo.gguf"
            p.write_bytes(b"GGUF")
            with self.assertRaises(GuardianError):
                audit_file(p)
            big = Path(td) / "grande.py"
            big.write_text("x = 1\n" + "# c\n" * 200000, encoding="utf-8")
            with self.assertRaises(GuardianError):
                audit_file(big)


class TestGuardianNoNucleo(unittest.TestCase):
    def _core(self, td):
        env = {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.update({k: v})
                                 for k, v in old.items()])
        return RoachCore(Hardware("fake", 8, 16.0, None, None, False))

    def test_handle_guardian(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "app.py"
            p.write_text(VULN, encoding="utf-8")
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.GUARDIAN,
                             "payload": {"path": str(p)}})
            self.assertTrue(r["ok"], r)
            self.assertGreater(r["payload"]["summary"]["crit"], 0)
            self.assertEqual(p.read_text(encoding="utf-8"), VULN)  # sem apply: intacto
            r2 = core.handle({"v": 1, "id": 2, "type": P.GUARDIAN,
                              "payload": {"path": str(p), "apply_fixes": True}})
            self.assertTrue(r2["ok"])
            self.assertEqual(r2["payload"]["summary"]["fixed"], 3)
            self.assertIn("verify=True", p.read_text(encoding="utf-8"))

    def test_handle_guardian_sem_path_e_erro_legivel(self):
        with tempfile.TemporaryDirectory() as td:
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.GUARDIAN, "payload": {}})
            self.assertFalse(r["ok"])
            self.assertIn("path", r["payload"]["error"])
            r2 = core.handle({"v": 1, "id": 2, "type": P.GUARDIAN,
                              "payload": {"path": str(Path(td) / "fantasma.py")}})
            self.assertFalse(r2["ok"])
            self.assertIn("nao encontrado", r2["payload"]["error"])

    def test_runtime_facade(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "app.py"
            p.write_text(CLEAN, encoding="utf-8")
            with RoachRuntime() as rk:
                out = rk.guardian_audit(str(p))
            self.assertEqual(out["summary"]["total"], 0)


class TestGuardianGateway(unittest.TestCase):
    """GUARDIAN e' admin-only: cliente/tenant recebe 403 (fora de CLIENT_TYPES)."""

    def test_guardian_so_admin_e_apply_seguro(self):
        import http.client
        import threading
        from stark_ai.roach.cloud import serve, CLIENT_TYPES
        from stark_ai.roach.tenants import TenantStore, TenantUsage

        self.assertNotIn(P.GUARDIAN, CLIENT_TYPES)
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            target = base / "app.py"
            target.write_text(VULN, encoding="utf-8")
            store = TenantStore(base / "tenants.json")
            _t, client_key = store.add("time-a", plan="server", daily_requests=10)
            usage = TenantUsage(base / "usage.json")
            old = os.environ.get("ROACH_LICENSE_PATH")
            os.environ["ROACH_LICENSE_PATH"] = str(base / "sem.txt")
            self.addCleanup(lambda: old is None and os.environ.pop("ROACH_LICENSE_PATH", None)
                            or (old is not None and os.environ.update({"ROACH_LICENSE_PATH": old})))
            core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
            server = serve(core, host="127.0.0.1", port=0, admin_token="adm-segredo",
                           tenant_store=store, usage=usage, log_path=base / "gw.jsonl")
            port = server.server_address[1]
            threading.Thread(target=server.serve_forever, daemon=True).start()
            self.addCleanup(server.server_close)
            self.addCleanup(server.shutdown)

            def post(token, payload):
                body = {"v": 1, "id": 1, "type": "GUARDIAN", "payload": payload}
                h = {"Content-Type": "application/json",
                     "Authorization": f"Bearer {token}"}
                conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
                try:
                    conn.request("POST", "/roach/1",
                                 body=json.dumps(body).encode(), headers=h)
                    resp = conn.getresponse()
                    return resp.status, resp.read().decode("utf-8")
                finally:
                    conn.close()

            st, _raw = post(client_key, {"path": str(target)})
            self.assertEqual(st, 403)
            st, raw = post("adm-segredo", {"path": str(target)})
            self.assertEqual(st, 200, raw)
            payload = json.loads(raw)["payload"]
            self.assertGreater(payload["summary"]["crit"], 0)
            self.assertEqual(target.read_text(encoding="utf-8"), VULN)
            st, raw = post("adm-segredo",
                           {"path": str(target), "apply_fixes": True})
            self.assertEqual(st, 200, raw)
            self.assertEqual(json.loads(raw)["payload"]["summary"]["fixed"], 3)
            self.assertIn("verify=True", target.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
