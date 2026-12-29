"""Testes da pesquisa web autorizada: SSRF guards, parser, gate duplo, auditoria."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import web as webmod                     # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402


class TestValidacaoURL(unittest.TestCase):
    def setUp(self):
        self._patch = patch.object(webmod, "resolve_public_ips",
                                   lambda h: {"93.184.216.34"})
        self._patch.start()
        self.addCleanup(self._patch.stop)

    def test_ips_publicos_e_privados(self):
        self.assertTrue(webmod.is_public_ip("8.8.8.8"))
        for ip in ("127.0.0.1", "10.0.0.5", "192.168.1.1", "169.254.1.1",
                   "224.0.0.1", "::1", "invalid"):
            self.assertFalse(webmod.is_public_ip(ip), ip)

    def test_url_ok_e_bloqueios(self):
        webmod.validate_url("https://example.com/pagina")
        webmod.validate_url("https://sub.example.com/x", ["example.com"])
        for url, why in [
            ("http://example.com/", "https"),
            ("https://user:pass@example.com/", "credencial"),
            ("https://example.com:8080/", "porta"),
            ("https://127.0.0.1/admin", "privado"),
            ("https://other.com/", "allowlist"),
        ]:
            domains = ["example.com"] if why == "allowlist" else None
            with self.assertRaises(ValueError, msg=why):
                webmod.validate_url(url, domains)


class TestExtracaoEParse(unittest.TestCase):
    def test_extract_ignora_script(self):
        raw = "<html><style>x{}</style><body><script>evil()</script><p>ola <b>mundo</b></p></body></html>"
        self.assertEqual(webmod.extract_text(raw), "ola mundo")

    def test_parse_ddg(self):
        raw = ('<a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fpt.wikipedia.org%2Fwiki%2FParis">Paris</a>'
               '<a class="result__snippet" href="#">capital da Franca</a>')
        out = webmod._parse_ddg(raw)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["url"], "https://pt.wikipedia.org/wiki/Paris")
        self.assertIn("capital", out[0]["snippet"])


class TestGateEContexto(unittest.TestCase):
    def test_gate_duplo(self):
        core = RoachCore(Hardware("f", 8, 16.0, None, None, False))
        ok, reason = core._web_allowed({"consent": True})
        self.assertFalse(ok)  # nucleo desligado por padrao
        core._web_enabled = True
        ok, reason = core._web_allowed({})
        self.assertFalse(ok)
        self.assertIn("consentimento", reason)
        ok, _ = core._web_allowed({"consent": True})
        self.assertTrue(ok)
        with patch.dict(os.environ, {"ROACH_WEB": "0"}):
            ok, _ = core._web_allowed({"consent": True})
            self.assertFalse(ok)

    def test_contexto_rotulado_nao_confiado(self):
        core = RoachCore(Hardware("f", 8, 16.0, None, None, False))
        fake = {"results": [{"title": "Paris", "url": "https://example.com/paris",
                             "snippet": "capital"}],
                "pages": [{"url": "https://example.com/paris", "text": "Paris e a capital."}]}
        with patch.object(webmod, "web_research", lambda q, fetch_top=2, allowed_domains=None: fake), \
             patch.object(webmod, "audit_web", lambda *a, **k: None):
            ctx, domains = core._web_context("capital da Franca")
        self.assertIn("NAO CONFIADO", ctx)
        self.assertIn("example.com", domains)


class TestAuditoria(unittest.TestCase):
    def test_log_so_com_hash(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "audit.log"
            webmod.audit_web("consulta secreta xyz", ["example.com"], True, "ok", path=path)
            line = json.loads(path.read_text(encoding="utf-8").strip())
        self.assertNotIn("consulta secreta", json.dumps(line))
        self.assertEqual(len(line["qhash"]), 16)
        self.assertEqual(line["domains"], ["example.com"])


if __name__ == "__main__":
    unittest.main()
