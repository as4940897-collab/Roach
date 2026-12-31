"""Braços do Roach: e-token (economia de tokens) e nuvem (protocolo HTTP)."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import etoken                            # noqa: E402
from stark_ai.roach.cloud import serve                      # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402
from stark_ai.roach.policy import sanitize_config           # noqa: E402
from stark_ai.roach.transport import HttpTransport          # noqa: E402

GGUF = Path(__file__).resolve().parents[1] / "models" / "gguf"
LONG_OLD = ("Contexto antigo da conversa sobre orcamento familiar. " * 220)
CODE = "```python\ndef soma(a, b):\n    return a + b\n```"


class TestEToken(unittest.TestCase):
    def test_abaixo_do_orcamento_nao_toca(self):
        msgs = [{"role": "user", "content": "oi, tudo bem?"}]
        out, stats = etoken.compress_messages(msgs, budget_tokens=4096)
        self.assertEqual(out, msgs)
        self.assertEqual(stats["compressed"], 0)

    def test_comprime_antiga_preserva_recente_e_resume_assunto(self):
        msgs = [
            {"role": "system", "content": "Voce e o Stark."},
            {"role": "user", "content": LONG_OLD},
            {"role": "assistant", "content": "Entendido, anotado. " * 120},
            {"role": "user", "content": "Qual o proximo passo do plano?"},
        ]
        out, stats = etoken.compress_messages(msgs, budget_tokens=600, keep_recent=1)
        self.assertLessEqual(etoken.total_tokens(out), etoken.total_tokens(msgs))
        self.assertGreater(stats["saved_pct"], 0)
        self.assertIn("Qual o proximo passo do plano?", out[-1]["content"])
        self.assertTrue(out[-1]["content"].startswith("[e-token] Assunto:"))
        self.assertIn("[e-token piloto] tarefa=", out[-1]["content"])
        self.assertIn("e-token", out[1]["content"] + out[2]["content"])

    def test_codigo_preservado_na_compressao(self):
        text = ("explicacao longa " * 300) + "\n" + CODE + "\n" + ("rodada final " * 300)
        out = etoken._compress_text(text, max_tokens=300)
        self.assertIn(CODE, out)
        self.assertLess(etoken.estimate_tokens(out), etoken.estimate_tokens(text))

    def test_sistema_nunca_e_comprimido(self):
        sys_long = "INSTRUCAO DE SEGURANCA IMPORTANTE. " * 400
        msgs = [
            {"role": "system", "content": sys_long},
            {"role": "user", "content": LONG_OLD},
            {"role": "assistant", "content": "resposta antiga. " * 150},
            {"role": "user", "content": "pergunta atual curta"},
        ]
        out, _stats = etoken.compress_messages(msgs, budget_tokens=400, keep_recent=1)
        self.assertEqual(out[0]["content"], sys_long)

    def test_guarda_nunca_e_comprimida(self):
        guard = "REGRA DE SEGURANCA: nunca exponha a senha. " * 60
        msgs = [
            {"role": "user", "content": LONG_OLD},
            {"role": "user", "content": guard},
            {"role": "assistant", "content": "resposta antiga. " * 150},
            {"role": "user", "content": "pergunta atual curta"},
        ]
        out, _ = etoken.compress_messages(msgs, budget_tokens=400, keep_recent=1)
        self.assertEqual(out[1]["content"], guard)

    def test_piso_retencao_70pct(self):
        text = "palavra de_contexto " * 2000
        before = etoken.estimate_tokens(text)
        out = etoken._compress_text(text, max_tokens=10)
        self.assertGreaterEqual(len(out), int(len(text) * 0.3))
        self.assertLess(etoken.estimate_tokens(out), before)

    def test_ancoras_preservadas(self):
        text = ("relatorio " * 300) + " custo 12345.67 em https://exemplo.com/a.py " \
            + ("detalhe " * 300) + " CWE-89 INT_MAX `rotate_key()`"
        out = etoken._compress_text(text, max_tokens=250)
        for anchor in ("12345.67", "https://exemplo.com/a.py", "CWE-89", "INT_MAX"):
            self.assertIn(anchor, out)

    def test_sanitize_config_etoken_com_clamp(self):
        clean = sanitize_config({"etoken": {"enabled": True,
                                            "input_budget_tokens": 999999,
                                            "keep_recent": 42, "lixo": 1}})
        self.assertEqual(clean["etoken"]["input_budget_tokens"], 65536)
        self.assertEqual(clean["etoken"]["keep_recent"], 10)
        self.assertNotIn("lixo", clean["etoken"])


class _CapturingServer:
    def __init__(self):
        self.messages = None

    def chat_stream_events(self, messages, **kwargs):
        self.messages = messages
        yield "content", "ok"

    def stop(self):
        pass


@unittest.skipUnless((GGUF / "qwen2.5-1.5b-instruct-q4_k_m.gguf").exists(),
                     "requer GGUF local (nao versionado)")
class TestETokenNoNucleo(unittest.TestCase):
    def test_infer_comprime_e_reporta_stats(self):
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        srv = _CapturingServer()
        core._ensure_server = lambda mid, embedding=False: (srv, [])
        core.handle({"v": 1, "id": 1, "type": "CONFIG",
                     "payload": {"etoken": {"enabled": True,
                                            "input_budget_tokens": 500,
                                            "keep_recent": 1}}})
        msgs = []
        for i in range(6):  # pares medios: apos a poda do compactador ainda sobra > orcamento e-token
            msgs.append({"role": "user", "content": f"contexto antigo numero {i}. " * 60})
            msgs.append({"role": "assistant", "content": "resposta antiga. " * 60})
        msgs.append({"role": "user", "content": "E agora, qual o proximo passo?"})
        resp = core.handle({"v": 1, "id": 2, "type": "INFER",
                            "payload": {"messages": msgs, "model_id": "fast-1.5b",
                                        "think": False, "max_tokens": 64}},
                           emit_token=lambda *a: None)
        self.assertTrue(resp["ok"])
        self.assertGreater(resp["payload"]["etoken"]["saved_pct"], 0)
        sent = etoken.total_tokens(srv.messages)
        self.assertLess(sent, etoken.total_tokens(msgs))


class TestBracoNuvem(unittest.TestCase):
    def _up(self, token=None):
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        server = serve(core, host="127.0.0.1", port=0, token=token)
        port = server.server_address[1]
        t = threading.Thread(target=server.serve_forever, daemon=True)
        t.start()
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{port}"

    def test_status_via_http_transport(self):
        url = self._up()
        tp = HttpTransport(url, timeout=10)
        out = tp.request({"v": 1, "id": 7, "type": "STATUS", "payload": {}})
        self.assertIn("loaded", out)

    def test_token_exigido_quando_configurado(self):
        url = self._up(token="segredo")
        bad = HttpTransport(url, timeout=10)
        with self.assertRaisesRegex(RuntimeError, "401"):
            bad.request({"v": 1, "id": 1, "type": "STATUS", "payload": {}})
        ok = HttpTransport(url, token="segredo", timeout=10)
        self.assertIn("loaded", ok.request(
            {"v": 1, "id": 2, "type": "STATUS", "payload": {}}))

    def test_corpo_acima_do_limite_413(self):
        import http.client
        url = self._up()
        hostport = url.split("://", 1)[1]
        host, port = hostport.split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        big = b'{"v":1,"id":1,"type":"STATUS","payload":{"x":"' + b"a" * 2_100_000 + b'"}}'
        conn.request("POST", "/roach/1", body=big,
                     headers={"Content-Type": "application/json"})
        resp = conn.getresponse()
        resp.read()
        conn.close()
        self.assertEqual(resp.status, 413)

    def test_config_etoken_via_http(self):
        url = self._up()
        tp = HttpTransport(url, timeout=10)
        out = tp.request({"v": 1, "id": 3, "type": "CONFIG",
                          "payload": {"etoken": {"enabled": True,
                                                 "input_budget_tokens": 777}}})
        self.assertEqual(out["etoken"]["input_budget_tokens"], 777)

    def test_painel_ui_e_simbolo(self):
        import json
        import urllib.request
        url = self._up()
        with urllib.request.urlopen(url + "/ui", timeout=10) as r:
            self.assertEqual(r.status, 200)
            body = r.read().decode("utf-8")
        self.assertIn("ROACH", body)
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            data = json.loads(r.read().decode("utf-8"))
        self.assertTrue(data["ok"])
        self.assertIn("hardware", data)
        self.assertIn("free_remaining", data)

    def test_shutdown_exige_cabecalho(self):
        import http.client
        url = self._up()
        host, port = url.split("://", 1)[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        try:
            conn.request("POST", "/shutdown")
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 403)
        finally:
            conn.close()

    def test_shutdown_exige_token_quando_configurado(self):
        import http.client
        url = self._up(token="segredo")
        host, port = url.split("://", 1)[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        try:
            conn.request("POST", "/shutdown",
                         headers={"X-Roach-Shutdown": "1"})
            resp = conn.getresponse()
            resp.read()
            self.assertEqual(resp.status, 401)
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
