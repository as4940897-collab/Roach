"""Gavetas neurais do Roach: compacta local, deduplica, abre sob demanda."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import protocol as P                     # noqa: E402
from stark_ai.roach.cloud import CLIENT_TYPES                # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402
from stark_ai.roach.drawers import DrawerError, DrawerStore  # noqa: E402
from stark_ai.roach.etoken import compress_messages          # noqa: E402
from stark_ai.roach.runtime import RoachRuntime              # noqa: E402

LONG = ("roteiro de instalacao do servidor de banco de dados com replicacao "
        "e backup verificado " * 40)


class TestGavetas(unittest.TestCase):
    def test_put_open_roundtrip_e_dedup(self):
        with tempfile.TemporaryDirectory() as td:
            s = DrawerStore(Path(td) / "d")
            m1 = s.put(LONG, label="instalacao BD", tags=["banco"])
            self.assertTrue(m1["id"].startswith("drawer-"))
            self.assertGreater(m1["saved_pct"], 50)
            self.assertFalse(m1["deduplicated"])
            m2 = s.put(LONG)
            self.assertEqual(m2["id"], m1["id"])
            self.assertTrue(m2["deduplicated"])
            opened = s.open(m1["id"])
            self.assertEqual(opened["content"], LONG)
            self.assertEqual(s.open(m1["id"][:10])["content"], LONG)  # prefixo
            self.assertEqual(s.stats()["drawers"], 1)
            self.assertGreater(s.stats()["bytes_raw"], s.stats()["bytes_packed"])

    def test_search_so_referencias_sem_conteudo(self):
        with tempfile.TemporaryDirectory() as td:
            s = DrawerStore(Path(td) / "d")
            s.put(LONG, label="instalacao BD", tags=["banco", "backup"])
            s.put("receita de bolo de cenoura com cobertura", label="culinaria")
            hits = s.search("backup banco replicacao")
            self.assertEqual(len(hits), 1)
            self.assertNotIn("content", hits[0])
            self.assertEqual(hits[0]["label"], "instalacao BD")
            self.assertEqual(s.search("inexistente-xyz"), [])
            with self.assertRaises(DrawerError):
                s.search("")
            with self.assertRaises(DrawerError):
                s.open("drawer-fantasma")
            with self.assertRaises(DrawerError):
                s.put("   ")

    def test_etoken_guarda_original_na_gaveta(self):
        with tempfile.TemporaryDirectory() as td:
            s = DrawerStore(Path(td) / "d")
            msgs = [{"role": "system", "content": "voce e util"},
                    {"role": "user", "content": LONG},
                    {"role": "assistant", "content": "entendido"},
                    {"role": "user", "content": "e o backup, como ficou?"}]
            out, stats = compress_messages(msgs, budget_tokens=120,
                                           keep_recent=1, drawer_store=s)
            self.assertTrue(stats["drawers"], stats)
            self.assertIn("gaveta-neural:", out[1]["content"])
            reopened = s.open(stats["drawers"][0])
            self.assertIn("replicacao", reopened["content"])  # texto completo volta
            self.assertLess(len(out[1]["content"]), len(LONG) + 200)


class TestDrawerNoNucleo(unittest.TestCase):
    def _core(self, td):
        env = {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.update({k: v})
                                 for k, v in old.items()])
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        core._drawers = DrawerStore(Path(td) / "gav")
        return core

    def test_handle_put_search_open_list(self):
        self.assertNotIn(P.DRAWER, CLIENT_TYPES)  # admin-only no gateway
        with tempfile.TemporaryDirectory() as td:
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.DRAWER,
                             "payload": {"action": "put", "content": LONG,
                                         "label": "instalacao BD"}})
            self.assertTrue(r["ok"], r)
            did = r["payload"]["drawer"]["id"]
            r = core.handle({"v": 1, "id": 2, "type": P.DRAWER,
                             "payload": {"action": "search", "query": "replicacao backup"}})
            self.assertEqual(r["payload"]["results"][0]["id"], did)
            r = core.handle({"v": 1, "id": 3, "type": P.DRAWER,
                             "payload": {"action": "open", "id": did}})
            self.assertEqual(r["payload"]["content"], LONG)
            r = core.handle({"v": 1, "id": 4, "type": P.DRAWER,
                             "payload": {"action": "list"}})
            self.assertEqual(r["payload"]["stats"]["drawers"], 1)
            r = core.handle({"v": 1, "id": 5, "type": P.DRAWER, "payload": {}})
            self.assertFalse(r["ok"])
            self.assertIn("acao desconhecida", r["payload"]["error"])

    def test_runtime_facade(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "nota.txt"
            f.write_text(LONG, encoding="utf-8")
            with RoachRuntime() as rk:
                out = rk.drawer({"action": "put", "path": str(f), "label": "nota"})
            self.assertTrue(out["drawer"]["id"].startswith("drawer-"))


if __name__ == "__main__":
    unittest.main()
