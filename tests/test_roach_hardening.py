"""Endurecimento do Roach: politica, disjuntor, diagnostico, notificacoes."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                 # noqa: E402
from stark_ai.roach import protocol as P               # noqa: E402
from stark_ai.roach.core import RoachCore              # noqa: E402
from stark_ai.roach.notify import NotificationBus      # noqa: E402
from stark_ai.roach.policy import sanitize_config, validate_infer  # noqa: E402
from stark_ai.roach.transport import PipeTransport     # noqa: E402

FAKE_HW = Hardware("fake", 8, 16.0, None, None, False)


class TestPolitica(unittest.TestCase):
    def test_config_clampa_e_filtra(self):
        clean = sanitize_config({
            "port_base": 99999,
            "eco_default": True,
            "lite": {"general-4b": {"ctx": 999999, "spec_type": "inventado",
                                    "cache_k": "q8_0", "threads": 999},
                     "modelo-fantasma": {"ctx": 2048}},
            "chave_desconhecida": 1})
        self.assertEqual(clean["port_base"], 65535)
        self.assertTrue(clean["eco_default"])
        self.assertNotIn("chave_desconhecida", clean)
        self.assertNotIn("modelo-fantasma", clean["lite"])
        opts = clean["lite"]["general-4b"]
        self.assertEqual(opts["ctx"], 32768)
        self.assertNotIn("spec_type", opts)
        self.assertEqual(opts["threads"], 64)

    def test_infer_valida(self):
        validate_infer({"messages": [{"role": "user", "content": "oi"}]})
        with self.assertRaises(ValueError):
            validate_infer({"messages": [{"role": "root", "content": "oi"}]})
        with self.assertRaises(ValueError):
            validate_infer({"messages": [{"role": "user", "content": "x" * 40000}]})
        with self.assertRaises(ValueError):
            validate_infer({"model_id": "nao-existe"})


class TestDisjuntor(unittest.TestCase):
    def test_abre_apos_5_falhas_e_fecha_no_sucesso(self):
        core = RoachCore(FAKE_HW)
        for _ in range(5):
            core._record_result("general-4b", False)
        self.assertTrue(core._circuit_open("general-4b"))
        core._record_result("general-4b", True)
        self.assertFalse(core._circuit_open("general-4b"))


class TestDiagnostico(unittest.TestCase):
    def test_servidor_morto_e_reparado(self):
        core = RoachCore(FAKE_HW)

        class FakeServer:
            port = 9  # porta fechada de verdade
            stopped = False

            def stop(self):
                FakeServer.stopped = True

        from stark_ai.roach.core import _Entry
        core._servers["general-4b"] = _Entry(FakeServer(), 1)
        report = core.diagnose(repair=True)
        codes = [f["code"] for f in report["findings"]]
        self.assertIn("servidor_morto", codes)
        self.assertEqual(report["repaired"], ["general-4b"])
        self.assertNotIn("general-4b", core._servers)


class TestNotificacoes(unittest.TestCase):
    def test_barramento_history_e_log(self):
        with tempfile.TemporaryDirectory() as td:
            log = Path(td) / "n.log"
            bus = NotificationBus(log_path=log)
            seen = []
            bus.subscribe(seen.append)
            n1 = bus.publish("warn", "core", "Titulo", "mensagem")
            bus.publish("info", "core", "Outro", "detalhe")
            self.assertEqual(len(seen), 2)
            hist = bus.history(since=n1.id)
            self.assertEqual(len(hist), 1)
            lines = log.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["title"], "Titulo")


NOTIFY_WORKER = '''
import sys, json
for line in sys.stdin:
    if not line.strip():
        continue
    m = json.loads(line)
    print(json.dumps({"v":1,"id":0,"type":"NOTIFY","payload":{"level":"info","source":"core","title":"Oi","message":"do worker","data":{}}}), flush=True)
    print(json.dumps({"v":1,"id":m["id"],"type":"RESPONSE","ok":True,"payload":{"content":"ok"}}), flush=True)
'''


class TestPipeNotify(unittest.TestCase):
    def test_rota_notificacao_assincrona(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "nw.py"
            script.write_text(NOTIFY_WORKER, encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(script)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, encoding="utf-8", bufsize=1)
            tp = PipeTransport(proc)
            got = []
            tp.on_notify = got.append
            out = tp.request(P.make_msg(P.HELLO, 5, {}))
            self.assertEqual(out["content"], "ok")
            self.assertEqual(len(got), 1)
            self.assertEqual(got[0]["title"], "Oi")
            tp.close()


if __name__ == "__main__":
    unittest.main()
