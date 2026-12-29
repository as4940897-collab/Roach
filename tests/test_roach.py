"""Testes do Roach sem carregar modelo LLM (protocolo, escalonamento, pipe)."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import protocol as P                     # noqa: E402
from stark_ai.roach.core import RoachCore, auto_think, plan_evictions  # noqa: E402
from stark_ai.roach.runtime import RoachRuntime              # noqa: E402
from stark_ai.roach.transport import PipeTransport, SupervisedPipeTransport  # noqa: E402

VRAM = {"coder-7b": 5.3, "general-4b": 2.9, "fast-1.5b": 1.4, "embed": 0.3}


class TestProtocolo(unittest.TestCase):
    def test_roundtrip_compacto(self):
        msg = P.make_msg(P.HELLO, 7, {"a": 1})
        line = P.encode(msg)
        self.assertEqual(line, '{"v":1,"id":7,"type":"HELLO","payload":{"a":1}}')
        self.assertEqual(P.decode(line), msg)

    def test_versao_errada_rejeita(self):
        with self.assertRaises(ValueError):
            P.decode('{"v":99,"id":1,"type":"HELLO","payload":{}}')

    def test_sem_id_rejeita(self):
        with self.assertRaises(ValueError):
            P.decode('{"v":1,"type":"HELLO","payload":{}}')


class TestEscalonamento(unittest.TestCase):
    def test_expulsa_lru_ate_caber(self):
        # residentes LRU->MRU: fast(1.4) + general(2.9); chega coder(5.3) em 7.0
        ev = plan_evictions(["fast-1.5b", "general-4b"], "coder-7b", 7.0, VRAM)
        self.assertEqual(ev, ["fast-1.5b", "general-4b"])

    def test_cabe_sem_expulsar(self):
        ev = plan_evictions(["fast-1.5b"], "embed", 7.0, VRAM)
        self.assertEqual(ev, [])


class TestRuntime(unittest.TestCase):
    def test_hello_capacidades(self):
        with RoachRuntime() as rk:
            caps = rk.hello()
        self.assertEqual(caps["protocol"], "roach/1")
        self.assertIn("models", caps)
        self.assertGreater(caps["budget_gb"], 0)

    def test_tipo_desconhecido_nao_derruba(self):
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        resp = core.handle({"v": 1, "id": 3, "type": "VOAR", "payload": {}})
        self.assertFalse(resp["ok"])
        self.assertIn("desconhecido", resp["payload"]["error"])


ECHO_WORKER = '''
import sys, json
for line in sys.stdin:
    if not line.strip():
        continue
    m = json.loads(line)
    for ch in "oi":
        print(json.dumps({"v":1,"id":m["id"],"type":"TOKEN","payload":{"text":ch}}), flush=True)
    print(json.dumps({"v":1,"id":m["id"],"type":"RESPONSE","ok":True,
                      "payload":{"content":"oi"}}), flush=True)
    if m["type"] == "SHUTDOWN":
        break
'''


class TestPipe(unittest.TestCase):
    def test_pipe_token_a_token(self):
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "echo_worker.py"
            script.write_text(ECHO_WORKER, encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(script)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, encoding="utf-8", bufsize=1)
            tp = PipeTransport(proc)
            toks = []
            # seta no payload: regressao do bug de encoding do locale (cp1252)
            out = tp.request(P.make_msg(P.INFER, 9, {"prompt": "oi →"}),
                             on_token=lambda t, m, k="content": toks.append(t))
            self.assertEqual(toks, ["o", "i"])
            self.assertEqual(out["content"], "oi")
            tp.close()

    def test_pipe_concorrente_nao_embaralha(self):
        # regressao: duas requisicoes simultaneas num pipe so — ids nao podem cruzar
        import threading
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "echo_worker.py"
            script.write_text(ECHO_WORKER, encoding="utf-8")
            proc = subprocess.Popen([sys.executable, str(script)],
                                    stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, encoding="utf-8", bufsize=1)
            tp = PipeTransport(proc)
            results = {}

            def call(n):
                results[n] = tp.request(P.make_msg(P.INFER, n, {"prompt": "oi"}))["content"]

            threads = [threading.Thread(target=call, args=(n,)) for n in (1, 2)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=20)
            self.assertFalse(any(t.is_alive() for t in threads), "pipe travou sob concorrencia")
            self.assertEqual(results, {1: "oi", 2: "oi"})
            tp.close()


class TestGGUF(unittest.TestCase):
    def test_sintetico(self):
        import struct
        from stark_ai.gguf import block_count, read_metadata

        def s(x):
            b = x.encode()
            return struct.pack("<Q", len(b)) + b

        blob = b"GGUF" + struct.pack("<IQQ", 3, 0, 2)
        blob += s("qwen3.block_count") + struct.pack("<I", 4) + struct.pack("<I", 28)
        blob += s("general.architecture") + struct.pack("<I", 8) + s("qwen3")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fake.gguf"
            p.write_bytes(blob)
            meta = read_metadata(p)
        self.assertEqual(block_count(meta), 28)
        self.assertEqual(meta["general.architecture"], "qwen3")

    def test_real_coder(self):
        from stark_ai.gguf import block_count, context_length, read_metadata
        from stark_ai.models import get as model_get
        path = model_get("coder-7b").path
        if not path.exists():
            self.skipTest("modelo nao baixado")
        meta = read_metadata(path)
        self.assertEqual(block_count(meta), 28)
        self.assertEqual(context_length(meta), 131072)


class TestPoliticasTerritorio(unittest.TestCase):
    def test_cpu_fraco_ctx2048_kv_q4(self):
        core = RoachCore(Hardware("f", 4, 4.0, None, None, False))
        kw = core._server_kwargs("coder-7b")
        self.assertEqual(kw["ngl"], 0)
        self.assertEqual(kw["ctx"], 2048)
        self.assertEqual(kw["cache_k"], "q4_0")

    def test_gpu_forte_integral(self):
        core = RoachCore(Hardware("f", 16, 24.0, "Fake", 8.0, True))
        kw = core._server_kwargs("general-4b")
        self.assertEqual(kw["ngl"], 99)
        self.assertEqual(kw["ctx"], 8192)
        self.assertEqual(kw["cache_k"], "q8_0")

    def test_orcamento_forcado_offload_parcial(self):
        import os
        from unittest.mock import patch

        from stark_ai.models import get as model_get
        hw = Hardware("f", 16, 24.0, "Fake", 8.0, True)
        core = RoachCore(hw)
        with patch.dict(os.environ, {"ROACH_BUDGET_GB": "2.0"}):
            ngl, gpu = core._ngl_and_gpu(model_get("general-4b"), hw)
        self.assertFalse(gpu)
        self.assertEqual(ngl, 0)

    def test_pick_port_livre(self):
        import socket
        port = RoachCore._pick_port()
        with socket.socket() as s:
            s.bind(("127.0.0.1", port))  # estava livre e continua ligavel

    def test_config_lite_tem_prioridade(self):
        core = RoachCore(Hardware("f", 16, 24.0, "Fake", 8.0, True))
        core.handle({"v": 1, "id": 1, "type": "CONFIG", "payload": {
            "lite": {"qwen3-1.7b": {"device": "gpu", "ctx": 4096, "flash_attn": "on",
                                    "cache_k": "q8_0", "cache_v": "q8_0",
                                    "spec_type": "ngram-simple", "parallel": 1}}}})
        kw = core._server_kwargs("qwen3-1.7b")
        self.assertEqual(kw["ctx"], 4096)
        self.assertEqual(kw["spec_type"], "ngram-simple")

    def test_lite_nao_prefere_cuda_quando_gpu_nao_cabe(self):
        from unittest.mock import patch

        core = RoachCore(Hardware("f", 16, 24.0, "Fake", 8.0, True))
        core._lite_opts["qwen3-1.7b"] = {"device": "gpu"}
        with patch.object(core, "_ngl_and_gpu", return_value=(0, False)):
            kw = core._server_kwargs("qwen3-1.7b")
        self.assertEqual(kw["ngl"], 0)
        self.assertFalse(kw["prefer_cuda"])

    def test_parametros_infer_invalidos(self):
        from stark_ai.roach.policy import validate_infer
        with self.assertRaises(ValueError):
            validate_infer({"messages": [{"role": "user", "content": "oi"}],
                            "max_tokens": 0})
        with self.assertRaises(ValueError):
            validate_infer({"messages": [{"role": "user", "content": "oi"}],
                            "temperature": 3})


class TestReasoningBudget(unittest.TestCase):
    def test_profundo_garante_teto(self):
        from stark_ai.roach.core import reasoning_budget
        self.assertEqual(reasoning_budget(True, 256), 1536)
        self.assertEqual(reasoning_budget(True, 2048), 2048)
        self.assertEqual(reasoning_budget(False, 256), 256)


class TestAutoMode(unittest.TestCase):
    def test_agil_para_simples(self):
        self.assertFalse(auto_think("oi, tudo bem?", "general-4b"))

    def test_profundo_para_analitico(self):
        self.assertTrue(auto_think("explique detalhadamente a inflacao", "general-4b"))

    def test_familia_nao_qwen3_nunca_pensa(self):
        self.assertFalse(auto_think("explique detalhadamente codigo", "coder-7b"))


DIE_WORKER = '''
import sys, json, os
for line in sys.stdin:
    if not line.strip():
        continue
    m = json.loads(line)
    print(json.dumps({"v":1,"id":m["id"],"type":"RESPONSE","ok":True,
                      "payload":{"content":"um"}}), flush=True)
    os._exit(1)
'''


class TestSupervisor(unittest.TestCase):
    def test_renasce_worker_morto(self):
        import time
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "die_worker.py"
            script.write_text(DIE_WORKER, encoding="utf-8")
            cmd = [sys.executable, str(script)]
            proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                    text=True, encoding="utf-8", bufsize=1)
            tp = SupervisedPipeTransport(proc, spawn_cmd=cmd, spawn_env=None)
            out1 = tp.request(P.make_msg(P.INFER, 1, {"prompt": "oi"}))
            self.assertEqual(out1["content"], "um")
            time.sleep(0.5)  # worker morre apos responder
            out2 = tp.request(P.make_msg(P.INFER, 2, {"prompt": "oi"}))
            self.assertEqual(out2["content"], "um")
            self.assertEqual(tp.stats()["restarts"], 1)
            tp.close()


class TestMecanismosNovos(unittest.TestCase):
    def test_compactacao_poda_miolo_e_preserva_sistema_e_ultima(self):
        from stark_ai.roach.core import compact_messages
        msgs = [{"role": "system", "content": "sys"}]
        for i in range(4):
            msgs.append({"role": "user", "content": f"pergunta {i} " + "a" * 400})
            msgs.append({"role": "assistant", "content": "b" * 400})
        msgs.append({"role": "user", "content": "ULTIMA PERGUNTA"})
        out, dropped = compact_messages(msgs, ctx_tokens=300)
        self.assertGreater(dropped, 0)
        self.assertEqual(out[0]["role"], "system")
        self.assertEqual(out[-1]["content"], "ULTIMA PERGUNTA")

    def test_spec_so_com_folga(self):
        from stark_ai.roach.core import should_speculate
        self.assertEqual(should_speculate("coder-7b", [], 7.0, VRAM), "fast-1.5b")
        self.assertIsNone(should_speculate("coder-7b", [], 6.0, VRAM))  # folga 0,7 < 1,4
        self.assertIsNone(should_speculate("fast-1.5b", [], 99.0, VRAM))

    def test_moe_pin_proporcional(self):
        from stark_ai.roach.core import moe_pin_layers
        n, cache = moe_pin_layers(36, True, 4.0, 17.0)
        self.assertTrue(1 <= n <= 36 and cache > 0)
        self.assertEqual(moe_pin_layers(36, True, 20.0, 17.0), (None, None))
        self.assertEqual(moe_pin_layers(36, False, 4.0, 17.0), (None, None))

    def test_higiene_termica(self):
        from stark_ai.roach.host import hygiene_decision
        quente = hygiene_decision(90, True, 80, "coder-7b")
        self.assertEqual(quente["downgrade_to"], "qwen3-1.7b")
        self.assertEqual(quente["throttle_tps"], 15)
        bateria = hygiene_decision(None, False, 50, "general-4b")
        self.assertEqual(bateria["throttle_tps"], 30)
        self.assertIsNone(bateria["downgrade_to"])
        normal = hygiene_decision(50, True, 90, "general-4b")
        self.assertIsNone(normal["throttle_tps"])
        self.assertEqual(normal["reasons"], [])
        morno = hygiene_decision(80, True, 90, "general-4b")  # 80°C e' calor normal de trabalho
        self.assertIsNone(morno["throttle_tps"])

    def test_higiene_modo_silencioso(self):
        from stark_ai.roach.host import hygiene_decision
        eco = hygiene_decision(50, True, 90, "general-4b", eco=True)
        self.assertEqual(eco["throttle_tps"], 25)
        self.assertIn("modo silencioso", eco["reasons"])
        quente_eco = hygiene_decision(80, True, 90, "general-4b", eco=True)
        self.assertEqual(quente_eco["throttle_tps"], 15)

    def test_config_eco_default(self):
        core = RoachCore(Hardware("f", 8, 16.0, None, None, False))
        resp = core.handle({"v": 1, "id": 1, "type": "CONFIG",
                            "payload": {"eco_default": True}})
        self.assertTrue(resp["payload"]["eco_default"])
        self.assertTrue(core._status()["eco_default"])

    def test_warm_previsao_pelo_texto(self):
        import time
        from types import SimpleNamespace
        from unittest.mock import patch
        core = RoachCore(Hardware("f", 8, 16.0, None, None, False))
        calls = []
        core._ensure_server = lambda mid, embedding=False, **kwargs: (
            calls.append(mid), (object(), []))[1]
        with tempfile.TemporaryDirectory() as td:
            fake_model = Path(td) / "coder.gguf"
            fake_model.touch()
            with patch("stark_ai.roach.core.get",
                       return_value=SimpleNamespace(path=fake_model)):
                resp = core.handle({"v": 1, "id": 1, "type": "WARM",
                                    "payload": {"text": "escreva uma funcao python de ordenacao"}})
                for _ in range(40):
                    if calls:
                        break
                    time.sleep(0.05)
        self.assertTrue(resp["payload"]["warming"])
        self.assertEqual(resp["payload"]["model_id"], "coder-7b")
        self.assertEqual(calls, ["coder-7b"])


if __name__ == "__main__":
    unittest.main()
