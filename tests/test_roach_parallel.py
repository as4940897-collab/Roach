"""Paralelismo do pipe Roach (v1.11): demux por ID, threads no worker, travas de estado."""
import os
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                 # noqa: E402
from stark_ai.roach import protocol as P               # noqa: E402
from stark_ai.roach.core import RoachCore              # noqa: E402
from stark_ai.roach.transport import PipeTransport, SupervisedPipeTransport  # noqa: E402

FAKE_HW = Hardware("fake", 8, 16.0, None, None, False)

DELAY_WORKER = '''
import sys, json, threading, time
lock = threading.Lock()
def send(obj):
    with lock:
        print(json.dumps(obj), flush=True)
def handle(m):
    rid = m["id"]
    delay = float((m.get("payload") or {}).get("delay", 0))
    send({"v":1,"id":rid,"type":"TOKEN","payload":{"text":f"t{rid}","model_id":"fake","kind":"content"}})
    time.sleep(delay)
    send({"v":1,"id":rid,"type":"RESPONSE","ok":True,"payload":{"content":f"resp-{rid}"}})
    if m["type"] == "SHUTDOWN":
        sys.exit(0)
for line in sys.stdin:
    if not line.strip():
        continue
    m = json.loads(line)
    threading.Thread(target=handle, args=(m,), daemon=True).start()
'''

DIE_WORKER = '''
import sys
for line in sys.stdin:
    if line.strip():
        sys.exit(3)
'''


def _spawn(tp_cls, script_src):
    td = tempfile.TemporaryDirectory()
    script = Path(td.name) / "w.py"
    script.write_text(script_src, encoding="utf-8")
    proc = subprocess.Popen([sys.executable, str(script)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True, encoding="utf-8", bufsize=1)
    return td, tp_cls(proc)


def _call(tp, rid, delay, results, order, toks):
    out = tp.request(P.make_msg(P.INFER, rid, {"delay": delay}),
                     on_token=lambda t, m, k="content": toks.setdefault(rid, []).append(t))
    results[rid] = out["content"]
    order.append(rid)


class TestDemux(unittest.TestCase):
    def test_fora_de_ordem_e_tokens_por_id(self):
        td, tp = _spawn(PipeTransport, DELAY_WORKER)
        results, order, toks = {}, [], {}
        t1 = threading.Thread(target=_call, args=(tp, 1, 0.7, results, order, toks))
        t2 = threading.Thread(target=_call, args=(tp, 2, 0.05, results, order, toks))
        t1.start()
        time.sleep(0.05)  # garante que o pedido 1 entra primeiro (e demora mais)
        t2.start()
        t1.join(timeout=15); t2.join(timeout=15)
        self.assertFalse(t1.is_alive() or t2.is_alive(), "pedidos travaram")
        self.assertEqual(order, [2, 1])  # o rapido termina antes: sem fila global
        self.assertEqual(results, {1: "resp-1", 2: "resp-2"})
        self.assertEqual(toks, {1: ["t1"], 2: ["t2"]})  # TOKEN nao cruza de pedido
        tp.close()
        td.cleanup()

    def test_paralelo_de_verdade(self):
        td, tp = _spawn(PipeTransport, DELAY_WORKER)
        results, order, toks = {}, [], {}
        threads = [threading.Thread(target=_call, args=(tp, i, 0.4, results, order, toks))
                   for i in range(1, 7)]
        t0 = time.time()
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        elapsed = time.time() - t0
        self.assertFalse(any(t.is_alive() for t in threads), "pedidos travaram")
        self.assertEqual(len(results), 6)
        self.assertLess(elapsed, 1.8, f"serializado demais: {elapsed:.2f}s (serial seria ~2.4s)")
        tp.close()
        td.cleanup()

    def test_worker_morre_falha_o_pendente(self):
        td, tp = _spawn(PipeTransport, DIE_WORKER)
        with self.assertRaises(RuntimeError) as ctx:
            tp.request(P.make_msg(P.HELLO, 1, {}))
        self.assertIn("morreu", str(ctx.exception))
        tp.close()
        td.cleanup()

    # Portado do espelho publico (sessao de 29/12): id apos timeout nunca
    # pode ser reutilizado (resposta tardia nao pode vazar p/ pedido novo).
    def test_id_de_timeout_nao_pode_ser_reutilizado(self):
        td, tp = _spawn(PipeTransport, DELAY_WORKER)
        tp.request_timeout = 0.1
        msg = P.make_msg(P.INFER, 37, {"delay": 0.4})
        with self.assertRaises(TimeoutError):
            tp.request(msg)
        with self.assertRaisesRegex(RuntimeError, "aposentado"):
            tp.request(msg)
        time.sleep(0.5)  # deixa chegar a RESPONSE tardia
        with self.assertRaisesRegex(RuntimeError, "aposentado"):
            tp.request(msg)
        tp.close()
        self.assertTrue(tp.proc.stdin.closed)
        self.assertTrue(tp.proc.stdout.closed)
        td.cleanup()


class TestWorkerReal(unittest.TestCase):
    def test_concorrente_hello_e_status(self):
        tp = PipeTransport.spawn()
        results, errors = {}, []

        def call(rid, type_):
            try:
                results[rid] = tp.request(P.make_msg(type_, rid, {}))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=call, args=(100 + i, P.HELLO)) for i in range(3)] + \
                  [threading.Thread(target=call, args=(200 + i, P.STATUS)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "worker real travou sob concorrencia")
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 6)
        for out in results.values():
            self.assertEqual(out.get("protocol"), "roach/1")
        tp.close()

    def test_supervisionado_concorrente_nao_perde_linhas(self):
        # regressao v1.11: o spawn supervisionado nao pode montar dois leitores
        # no mesmo stdout (eles roubavam RESPONSEs um do outro e o pedido travava)
        tp = SupervisedPipeTransport.spawn()
        results, errors = {}, []

        def call(rid, type_):
            try:
                results[rid] = tp.request(P.make_msg(type_, rid, {}))
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=call, args=(300 + i, P.HELLO if i % 2 else P.STATUS))
                   for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads), "supervisionado perdeu linhas sob concorrencia")
        self.assertEqual(errors, [])
        self.assertEqual(len(results), 8)
        for out in results.values():
            self.assertEqual(out.get("protocol"), "roach/1")
        tp.close()

    def test_modo_serial_pela_valvula(self):
        with mock.patch.dict(os.environ, {"ROACH_PARALLEL": "0"}):
            tp = PipeTransport.spawn()
        try:
            out = tp.request(P.make_msg(P.HELLO, 1, {}))
            self.assertEqual(out.get("protocol"), "roach/1")
        finally:
            tp.close()


class TestNucleoConcorrente(unittest.TestCase):
    def test_handle_touch_status_em_paralelo(self):
        core = RoachCore(FAKE_HW)
        errors: list[Exception] = []

        def hammer():
            try:
                for _ in range(25):
                    resp = core.handle({"v": 1, "id": 1, "type": P.HELLO, "payload": {}})
                    assert resp["ok"], resp
                    core._touch("general-4b")
                    core.loaded()
                    core._status()
            except Exception as e:  # noqa: BLE001 - o teste quer capturar qualquer vazamento
                errors.append(e)

        threads = [threading.Thread(target=hammer) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30)
        self.assertFalse(any(t.is_alive() for t in threads))
        self.assertEqual(errors, [])
        self.assertEqual(core.requests, 8 * 25)


if __name__ == "__main__":
    unittest.main()
