"""Ciclo de vida dos modelos no Roach: ociosidade (TTL), recuperacao e retry."""
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach.core import RoachCore, _Entry           # noqa: E402
from stark_ai.roach.policy import sanitize_config           # noqa: E402

FAKE_HW = Hardware("fake", 8, 16.0, None, None, False)      # orcamento 8.8 GB (RAM)
SMALL_HW = Hardware("fake", 8, 4.0, None, None, False)      # orcamento 2.2 GB (RAM)


class _FakeServer:
    instances: list["_FakeServer"] = []
    fail_first = False

    def __init__(self, spec=None, port=0, **kwargs):
        self.spec = spec
        self.port = port or 19000 + len(_FakeServer.instances)
        self.kwargs = kwargs
        self.starts = 0
        self.stopped = False
        self.proc = None
        _FakeServer.instances.append(self)

    def start(self, wait_s: int = 180) -> None:
        self.starts += 1
        if _FakeServer.fail_first:
            _FakeServer.fail_first = False
            raise RuntimeError("llama-server encerrou (codigo 3221225794). Log: x")
        self.proc = _FakeProc()

    def stop(self) -> None:
        self.stopped = True
        self.proc = None


class _FakeProc:
    def __init__(self, alive: bool = True):
        self.alive = alive

    def poll(self):
        return None if self.alive else 1


class TestOciosidade(unittest.TestCase):
    def setUp(self):
        self.core = RoachCore(FAKE_HW)
        self.core._idle_ttl_s = 60.0

    def test_reap_descarta_ocioso_e_preserva_recente(self):
        velho, novo = _FakeServer(), _FakeServer()
        self.core._servers["fast-1.5b"] = _Entry(velho, 1, last_used_ts=0.0)
        self.core._servers["general-4b"] = _Entry(novo, 2, last_used_ts=100.0)
        out = self.core.reap_idle(now=120.0)
        self.assertEqual(out, ["fast-1.5b"])
        self.assertTrue(velho.stopped)
        self.assertFalse(novo.stopped)
        self.assertNotIn("fast-1.5b", self.core._servers)
        self.assertIn("general-4b", self.core._servers)

    def test_reap_nao_interrompe_inferencia_em_andamento(self):
        srv = _FakeServer()
        self.core._servers["fast-1.5b"] = _Entry(srv, 1, last_used_ts=0.0)
        segurou, liberar = threading.Event(), threading.Event()

        def segura_lock():
            with self.core._infer_lock:
                segurou.set()
                liberar.wait(timeout=5)

        t = threading.Thread(target=segura_lock)
        t.start()
        self.assertTrue(segurou.wait(timeout=5))
        self.assertEqual(self.core.reap_idle(now=10_000.0), [])
        self.assertFalse(srv.stopped)
        liberar.set()
        t.join(timeout=5)
        self.assertEqual(self.core.reap_idle(now=10_000.0), ["fast-1.5b"])
        self.assertTrue(srv.stopped)

    def test_ttl_zero_desliga(self):
        self.core._idle_ttl_s = 0.0
        srv = _FakeServer()
        self.core._servers["fast-1.5b"] = _Entry(srv, 1, last_used_ts=0.0)
        self.assertEqual(self.core.reap_idle(now=10_000.0), [])
        self.assertFalse(srv.stopped)

    def test_status_expoe_idle(self):
        self.core._servers["fast-1.5b"] = _Entry(_FakeServer(port=12345), 1)
        st = self.core._status()
        self.assertEqual(st["idle_ttl_s"], 60.0)
        self.assertIn("idle_s", st["loaded"]["fast-1.5b"])


class TestRecuperacao(unittest.TestCase):
    def setUp(self):
        _FakeServer.instances.clear()
        _FakeServer.fail_first = False
        self.core = RoachCore(FAKE_HW)
        self.core._idle_ttl_s = 0.0  # sem thread reaper nos testes

    def test_servidor_morto_no_ensure_e_substituido(self):
        with mock.patch("stark_ai.engine.LlamaServer", _FakeServer):
            srv1, _ = self.core._ensure_server("fast-1.5b")
            self.assertEqual(len(_FakeServer.instances), 1)
            srv1.proc.alive = False  # processo morreu (kill/crash)
            srv2, _ = self.core._ensure_server("fast-1.5b")
            self.assertEqual(len(_FakeServer.instances), 2)
            self.assertIsNot(srv1, srv2)
            self.assertEqual(srv2.starts, 1)
            self.assertTrue(srv1.stopped)

    def test_falha_dll_libera_residentes_e_retenta_uma_vez(self):
        residente = _FakeServer()
        _FakeServer.instances.clear()  # conta so as tentativas de subir o novo modelo
        self.core._servers["general-4b"] = _Entry(residente, 1)
        _FakeServer.fail_first = True
        with mock.patch("stark_ai.engine.LlamaServer", _FakeServer), \
                mock.patch("stark_ai.roach.core.time.sleep", lambda *_: None):
            srv, _ = self.core._ensure_server("fast-1.5b")
        self.assertTrue(residente.stopped)
        self.assertNotIn("general-4b", self.core._servers)
        self.assertEqual(srv.starts, 1)
        self.assertEqual(len(_FakeServer.instances), 2)  # tentativa falha + retry ok

    def test_warm_nao_expulsa_quando_orcamento_esta_cheio(self):
        core = RoachCore(SMALL_HW)
        core._idle_ttl_s = 0.0
        core._servers["fast-1.5b"] = _Entry(_FakeServer(), 1)  # 1.4 GB de 2.2
        called = []
        core._ensure_server = lambda mid, embedding=False: (called.append(mid), (object(), []))[1]
        resp = core.warm({"model_id": "general-4b"})  # 2.9 GB nao cabe junto
        self.assertFalse(resp["warming"])
        self.assertEqual(resp["reason"], "orcamento_cheio")
        time.sleep(0.1)
        self.assertEqual(called, [])
        self.assertIn("fast-1.5b", core._servers)

    def test_config_idle_ttl_sanitizado(self):
        self.assertEqual(sanitize_config({"idle_ttl_s": 999999})["idle_ttl_s"], 86400.0)
        self.assertEqual(sanitize_config({"idle_ttl_s": -5})["idle_ttl_s"], 0.0)
        self.assertNotIn("idle_ttl_s", sanitize_config({"idle_ttl_s": "abc"}))
        resp = RoachCore(FAKE_HW).handle({"v": 1, "id": 1, "type": "CONFIG",
                                          "payload": {"idle_ttl_s": 45}})
        self.assertEqual(resp["payload"]["idle_ttl_s"], 45.0)

    # Portados do espelho publico (sessao de 29/12 na copia de Downloads):
    # corridas do warm sob lock — nunca podem expulsar residente.
    def test_warm_nao_expulsa_residente_ao_falhar_carga(self):
        core = RoachCore(FAKE_HW)
        core._idle_ttl_s = 0.0
        core._budget = lambda hw: 10.0
        resident = _FakeServer()
        core._servers["fast-1.5b"] = _Entry(resident, 1)
        _FakeServer.fail_first = True
        spec = mock.Mock(path=mock.Mock(exists=mock.Mock(return_value=True)))
        with mock.patch("stark_ai.engine.LlamaServer", _FakeServer), \
                mock.patch("stark_ai.roach.core.get", return_value=spec), \
                mock.patch.object(core, "_server_kwargs", return_value={}), \
                mock.patch.object(core, "_pick_port", return_value=12345):
            self.assertTrue(core.warm({"model_id": "general-4b"})["warming"])
            deadline = time.time() + 5
            while core._warming and time.time() < deadline:
                time.sleep(0.01)
        self.assertFalse(core._warming)
        self.assertIn("fast-1.5b", core._servers)
        self.assertFalse(resident.stopped)

    def test_warm_revalida_orcamento_depois_de_esperar_lock(self):
        core = RoachCore(FAKE_HW)
        core._idle_ttl_s = 0.0
        resident = _FakeServer()
        core._servers["fast-1.5b"] = _Entry(resident, 1)
        budget = [4.5]
        core._budget = lambda hw: budget[0]
        called = []
        core._ensure_server = lambda mid, embedding=False, **kwargs: called.append(mid)
        with mock.patch("stark_ai.roach.core.get",
                        return_value=type("Spec", (), {
                            "path": type("Path", (), {"exists": lambda self: True})()})()):
            self._check_warm_budget_race(core, budget, called, resident)

    def _check_warm_budget_race(self, core, budget, called, resident):
        core._infer_lock.acquire()
        try:
            resp = core.warm({"model_id": "general-4b"})
            self.assertTrue(resp["warming"])
            budget[0] = 2.0
        finally:
            core._infer_lock.release()
        deadline = time.time() + 5
        while core._warming and time.time() < deadline:
            time.sleep(0.01)
        self.assertFalse(core._warming)
        self.assertEqual(called, [])
        self.assertIn("fast-1.5b", core._servers)
        self.assertFalse(resident.stopped)


if __name__ == "__main__":
    unittest.main()
