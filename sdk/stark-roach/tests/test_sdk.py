"""Testes do SDK stark-roach (fake transport + HTTP real em loopback)."""
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))          # SDK
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))        # motor Stark

from stark_roach import RoachConfig, RoachError, local_runtime, remote_runtime  # noqa: E402


class FakeTransport:
    def __init__(self):
        self.calls = []

    def request(self, msg, on_token=None):
        self.calls.append(msg)
        t = msg["type"]
        if t == "HELLO":
            return {"protocol": "roach/1"}
        if t == "STATUS":
            return {"loaded": {}}
        if t == "CONFIG":
            return {"etoken": (msg.get("payload") or {}).get("etoken", {})}
        if t == "INFER":
            if on_token:
                on_token("ola", "fake-1", "content")
            return {"content": "ola", "model_id": "fake-1", "mode": "agil",
                    "eco": False, "etoken": {"before": 100, "after": 40, "saved_pct": 60.0},
                    "compacted": 0}
        if t == "EMBED":
            return {"vectors": [[0.1, 0.2]]}
        if t == "GUARDIAN":
            return {"findings": [], "summary": {"total": 0, "crit": 0, "fixed": 0}}
        if t == "TRAIN":
            return {"action": "validate", "report": {"ok": True, "valid": 3}}
        if t == "SENTINEL":
            return {"action": "analyze", "report": {"summary": {"total": 1}}}
        if t == "DRAWER":
            return {"action": "search", "results": [{"id": "drawer-abc"}]}
        return {}

    def close(self):
        pass


class TestConfig(unittest.TestCase):
    def test_clamps_e_payload(self):
        cfg = RoachConfig(etoken_enabled=True, etoken_input_budget_tokens=4096)
        p = cfg.to_payload()
        self.assertEqual(p["etoken"]["input_budget_tokens"], 4096)
        with self.assertRaises(ValueError):
            RoachConfig(etoken_input_budget_tokens=10)
        with self.assertRaises(ValueError):
            RoachConfig(etoken_keep_recent=99)


class TestFakeTransport(unittest.TestCase):
    def test_hello_infer_stream_e_erros(self):
        from stark_roach import RoachClient
        tp = FakeTransport()
        rk = RoachClient(transport=tp)
        self.assertEqual(rk.hello()["protocol"], "roach/1")
        seen = []
        out = rk.infer(prompt="oi", on_token=lambda t, m, k: seen.append(t))
        self.assertEqual(out.content, "ola")
        self.assertEqual(seen, ["ola"])
        self.assertEqual(out.etoken["saved_pct"], 60.0)
        self.assertEqual(rk.embed(["x"]), [[0.1, 0.2]])
        rk.close()

    def test_guardian_audit_payload(self):
        from stark_roach import RoachClient
        tp = FakeTransport()
        rk = RoachClient(transport=tp)
        out = rk.guardian_audit(r"C:\proj\app.py", apply_fixes=True)
        self.assertEqual(out["summary"]["total"], 0)
        last = tp.calls[-1]
        self.assertEqual(last["type"], "GUARDIAN")
        self.assertEqual(last["payload"]["path"], r"C:\proj\app.py")
        self.assertTrue(last["payload"]["apply_fixes"])
        rk.close()

    def test_trainer_payload(self):
        from stark_roach import RoachClient
        tp = FakeTransport()
        rk = RoachClient(transport=tp)
        out = rk.trainer({"action": "validate", "path": "data/train.jsonl"})
        self.assertTrue(out["report"]["ok"])
        self.assertEqual(tp.calls[-1]["type"], "TRAIN")
        self.assertEqual(tp.calls[-1]["payload"]["action"], "validate")
        rk.close()

    def test_sentinel_payload(self):
        from stark_roach import RoachClient
        tp = FakeTransport()
        rk = RoachClient(transport=tp)
        out = rk.sentinel({"action": "analyze", "path": "logs/eventos.jsonl"})
        self.assertEqual(out["report"]["summary"]["total"], 1)
        self.assertEqual(tp.calls[-1]["type"], "SENTINEL")
        rk.close()

    def test_drawer_payload(self):
        from stark_roach import RoachClient
        tp = FakeTransport()
        rk = RoachClient(transport=tp)
        out = rk.drawer({"action": "search", "query": "backup"})
        self.assertEqual(out["results"][0]["id"], "drawer-abc")
        self.assertEqual(tp.calls[-1]["type"], "DRAWER")
        rk.close()


class TestRegistroExterno(unittest.TestCase):
    def test_registro_e_protecao_de_nativo(self):
        import tempfile
        from stark_ai.models import REGISTRY, register_external
        before = REGISTRY["coder-7b"].file
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "meu-teste-sdk.gguf"
            fake.write_bytes(b"GGUF")
            with self.assertRaises(ValueError):
                register_external("coder-7b", str(fake), 2.0)
            with self.assertRaises(ValueError):  # caminho relativo
                register_external("relativo-teste", "meu-teste-sdk.gguf", 2.0)
            with self.assertRaises(ValueError):  # inexistente
                register_external("fantasma-teste", str(Path(td) / "nao-existe.gguf"), 2.0)
            spec = register_external("meu-teste-sdk", str(fake), 2.5, family="qwen2.5")
            self.assertIn("meu-teste-sdk", REGISTRY)
            self.assertEqual(str(spec.path).lower().endswith("meu-teste-sdk.gguf"), True)
            self.assertEqual(REGISTRY["coder-7b"].file, before)
            REGISTRY.pop("meu-teste-sdk", None)

    def test_config_registra_e_reporta(self):
        import tempfile
        from stark_ai.hardware import Hardware
        from stark_ai.roach.core import RoachCore
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "via-config.gguf"
            fake.write_bytes(b"GGUF")
            resp = core.handle({"v": 1, "id": 1, "type": "CONFIG", "payload": {
                "register_models": [
                    {"id": "via-config", "path": str(fake), "vram_gb": 2.0},
                    {"id": "coder-7b", "path": str(fake), "vram_gb": 2.0},
                ]}})
            self.assertTrue(resp["ok"])
            self.assertEqual(resp["payload"]["registered_models"], ["via-config"])
            self.assertEqual(resp["payload"]["rejected_models"], [])
            from stark_ai.models import REGISTRY
            REGISTRY.pop("via-config", None)


class TestHardening(unittest.TestCase):
    def test_id_invalido_rejeitado(self):
        import tempfile
        from stark_ai.models import REGISTRY, register_external
        with tempfile.TemporaryDirectory() as td:
            fake = Path(td) / "x.gguf"
            fake.write_bytes(b"GGUF")
            for bad in ("", "Com Espaco", "a" * 65, "../x"):
                with self.assertRaises(ValueError):
                    register_external(bad, str(fake), 2.0)
            self.assertNotIn("Com Espaco", REGISTRY)

    def test_raiz_permitida_contenção(self):
        import os
        import tempfile
        from unittest.mock import patch
        from stark_ai.models import REGISTRY, register_external
        with tempfile.TemporaryDirectory() as td:
            inside = Path(td) / "dentro.gguf"
            inside.write_bytes(b"GGUF")
            outside = Path(td).parent / "fora-sdk.gguf"
            outside.write_bytes(b"GGUF")
            try:
                with patch.dict(os.environ, {"ROACH_MODEL_ROOTS": td}):
                    register_external("dentro-sdk", str(inside), 2.0)
                    with self.assertRaises(ValueError):
                        register_external("fora-sdk", str(outside), 2.0)
            finally:
                REGISTRY.pop("dentro-sdk", None)
                REGISTRY.pop("fora-sdk", None)
                outside.unlink(missing_ok=True)

    def test_token_http_fora_loopback_rejeitado(self):
        from stark_roach import RoachClient
        with self.assertRaises(ValueError):
            RoachClient(base_url="http://192.168.0.10:8799", token="segredo")
        RoachClient(base_url="http://127.0.0.1:8799", token="segredo")  # loopback ok
        RoachClient(base_url="https://exemplo.com:8799", token="segredo")  # tls ok


class TestExemplo(unittest.TestCase):
    def test_quickstart_importa_sem_erro_de_assinatura(self):
        import ast
        src = (Path(__file__).resolve().parents[1] / "examples" / "quickstart.py")
        tree = ast.parse(src.read_text(encoding="utf-8"))
        names = {(getattr(n, "attr", None) or getattr(n, "id", ""))
                 for n in ast.walk(tree) if isinstance(n, (ast.Attribute, ast.Name))}
        self.assertIn("RoachConfig", names)
        src_text = src.read_text(encoding="utf-8")
        self.assertIn("etoken_input_budget_tokens=4096", src_text)


class TestRemoteHTTP(unittest.TestCase):
    def test_status_e_config_via_gateway(self):
        from stark_ai.hardware import Hardware
        from stark_ai.roach.cloud import serve
        from stark_ai.roach.core import RoachCore

        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        server = serve(core, host="127.0.0.1", port=0)
        port = server.server_address[1]
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            rk = remote_runtime(f"http://127.0.0.1:{port}", timeout=10)
            self.assertIn("loaded", rk.status())
            out = rk.configure(RoachConfig(etoken_input_budget_tokens=777))
            self.assertEqual(out["etoken"]["input_budget_tokens"], 777)
        finally:
            server.shutdown()

    def test_sem_transporte_sem_url_erro_legivel(self):
        from stark_roach import RoachClient
        with self.assertRaises(RoachError):
            RoachClient().hello()


if __name__ == "__main__":
    unittest.main()
