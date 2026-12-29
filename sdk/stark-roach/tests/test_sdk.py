"""Testes do SDK stark-roach (fake transport + HTTP real em loopback)."""
import sys
import threading
import unittest
from pathlib import Path
from unittest import mock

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


class TestRetry(unittest.TestCase):
    def test_backoff_usa_atraso_configurado_e_retry_after(self):
        from stark_roach import RoachClient

        client = RoachClient(base_url="https://example.com", retries=2,
                             retry_delay_s=0.2)
        with mock.patch.object(client, "_http_once",
                               side_effect=[RoachError("busy"), RoachError("busy"),
                                            {"ok": True}]), \
                mock.patch("stark_roach.client.time.sleep") as sleep:
            self.assertEqual(client._http_call({"v": 1}), {"ok": True})
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [0.2, 0.4])

        retry = RoachError("busy")
        retry._retry_after = "3"
        with mock.patch.object(client, "_http_once",
                               side_effect=[retry, {"ok": True}]), \
                mock.patch("stark_roach.client.time.sleep") as sleep:
            self.assertEqual(client._http_call({"v": 1}), {"ok": True})
        sleep.assert_called_once_with(3.0)

    def test_retry_after_data_http(self):
        from datetime import datetime, timedelta, timezone
        from email.utils import format_datetime
        from stark_roach import RoachClient

        header = format_datetime(datetime.now(timezone.utc) + timedelta(seconds=30),
                                 usegmt=True)
        delay = RoachClient._retry_hint(header, 0, retry_delay_s=0.2)
        self.assertGreater(delay, 25)
        self.assertLessEqual(delay, 30)

    def test_remote_runtime_expoe_configuracao_de_retry(self):
        runtime = remote_runtime("http://127.0.0.1:8799", retries=4,
                                 retry_delay_s=0.25)
        self.assertEqual(runtime.retries, 4)
        self.assertEqual(runtime.retry_delay_s, 0.25)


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
