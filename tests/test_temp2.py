"""temp2: vigia consentido local — hardware, contadores, limite free, revocacao."""
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402
from stark_ai.roach.temp2 import Temp2                       # noqa: E402

HW = Hardware("FakeCPU 8", 8, 16.0, "FakeGPU 8GB", 8.0, True)
GGUF = Path(__file__).resolve().parents[1] / "models" / "gguf"


class TestTemp2(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.t2 = Temp2(log_dir=Path(self.tmp.name), free_daily_limit=3)

    def test_hardware_so_modelo_sem_identificador(self):
        s = Temp2.hardware_summary(HW)
        self.assertEqual(s["vram_gb"], 8.0)
        self.assertNotIn("serial", str(s).lower())
        self.assertNotIn("mac", str(s).lower())

    def test_registro_e_limite_transparente(self):
        for _ in range(3):
            self.assertIsNone(self.t2.check_free())
            self.t2.record("infer", "qwen3-1.7b", tokens_est=120, seconds=1.5)
        blocked = self.t2.check_free()
        self.assertIsNotNone(blocked)
        self.assertIn("gratuito", blocked)
        self.assertEqual(self.t2.free_remaining(), 0)
        self.assertTrue((Path(self.tmp.name) / "temp2.jsonl").exists())

    def test_limite_sobrevive_a_reinicio(self):
        for _ in range(3):
            self.t2.record("infer", "qwen3-1.7b", tokens_est=100)
        # falha/bloqueio nao consome cota
        self.t2.record("infer", "qwen3-1.7b", ok=False)
        self.assertEqual(self.t2.today_count(), 3)
        novo = Temp2(log_dir=Path(self.tmp.name), free_daily_limit=3)
        self.assertEqual(novo.today_count(), 3)
        self.assertEqual(novo.free_remaining(), 0)
        self.assertIsNotNone(novo.check_free())

    def test_resumo_mensal_sem_conteudo(self):
        self.t2.record("infer", "qwen3-1.7b", tokens_est=200, ok=True)
        self.t2.record("infer", "coder-7b", tokens_est=80, ok=False)
        s = self.t2.monthly_summary(HW)
        self.assertEqual(s["requests"], 2)
        self.assertEqual(s["tokens_est"], 280)
        self.assertEqual(s["errors"], 1)
        flat = str(s).lower()
        self.assertNotIn("prompt", flat)
        self.assertNotIn("content", flat)

    def test_export_so_com_consentimento_e_revoga(self):
        with self.assertRaises(PermissionError):
            self.t2.export_optin(HW)
        self.t2.consent = True
        pkg = self.t2.export_optin(HW)
        self.assertEqual(pkg["kind"], "stark-temp2")
        self.assertEqual(pkg["consent_version"], "1.0")
        self.t2.record("infer", "qwen3-1.7b")
        self.t2.revoke()
        self.assertFalse(self.t2.consent)
        self.assertFalse((Path(self.tmp.name) / "temp2.jsonl").exists())


class _FakeSrv:
    messages = None

    def chat_stream_events(self, messages, **kw):
        _FakeSrv.messages = messages
        yield "content", "ok"

    def stop(self):
        pass


@unittest.skipUnless((GGUF / "qwen2.5-1.5b-instruct-q4_k_m.gguf").exists(),
                     "requer GGUF local (nao versionado)")
class TestTemp2NoNucleo(unittest.TestCase):
    def test_infer_bloqueia_no_limite_e_registra(self):
        import os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as td, \
                patch.dict(os.environ, {"ROACH_LICENSE_PATH": str(Path(td) / "sem-licenca.txt")}):
            core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
            core._temp2 = Temp2(log_dir=Path(td) / "logs", free_daily_limit=1)
            core._ensure_server = lambda mid, embedding=False: (_FakeSrv(), [])
            payload = {"messages": [{"role": "user", "content": "oi"}],
                       "model_id": "fast-1.5b", "think": False, "max_tokens": 8}
            r1 = core.handle({"v": 1, "id": 1, "type": "INFER", "payload": dict(payload)},
                             emit_token=lambda *a: None)
            self.assertTrue(r1["ok"])
            r2 = core.handle({"v": 1, "id": 2, "type": "INFER", "payload": dict(payload)},
                             emit_token=lambda *a: None)
            self.assertFalse(r2["ok"])
            self.assertIn("gratuito", r2["payload"]["error"])


if __name__ == "__main__":
    unittest.main()
