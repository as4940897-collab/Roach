"""Braco SENTINEL (CyberCoder Enterprise): analise dos proprios logs, so recomenda."""
import json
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
from stark_ai.roach.runtime import RoachRuntime              # noqa: E402
from stark_ai.roach.sentinel import (SentinelError, SentinelStore,  # noqa: E402
                                     analyze_events)


def _events(path: Path, rows) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def _base_rows():
    rows = []
    # forca bruta: 12 falhas mesma origem+usuario
    for i in range(12):
        rows.append({"ts": f"2026-12-30T10:{i:02d}:00", "type": "auth_failed",
                     "source_ip": "203.0.113.9", "user": "ana", "host": "srv-01"})
    # stuffing: mesma origem, 12 falhas, 6 usuarios
    for i in range(6):
        for j in range(2):
            rows.append({"ts": "2026-12-30T11:00:00", "type": "auth_failed",
                         "source_ip": "198.51.100.7", "user": f"u{i}", "host": "srv-02"})
    # varredura: 20 portas distintas
    for p in range(20):
        rows.append({"ts": "2026-12-30T12:00:00", "type": "flow",
                     "source_ip": "192.0.2.55", "host": "srv-03", "dest_port": 1000 + p})
    # egresso volumoso + evento critico
    rows.append({"ts": "2026-12-30T13:00:00", "type": "flow", "source_ip": "10.0.0.5",
                 "host": "srv-04", "dest_ip": "203.0.113.200", "dest_port": 443,
                 "bytes_out": 250_000_000})
    rows.append({"ts": "2026-12-30T13:05:00", "type": "security_tool_disabled",
                 "source_ip": "10.0.0.5", "user": "root", "host": "srv-04"})
    rows.append({"ts": "2026-12-30T13:06:00", "type": "auth_failed"})  # invalido? nao: type ok
    return rows


class TestAnalise(unittest.TestCase):
    def test_regras_e_recomendacoes_no_proprio_perimetro(self):
        with tempfile.TemporaryDirectory() as td:
            p = _events(Path(td) / "ev.jsonl", _base_rows())
            r = analyze_events(p)
            rules = {i["rule"] for i in r["incidents"]}
            self.assertTrue({"brute_force", "credential_stuffing", "port_scan_suspect",
                             "large_egress", "privilege_or_security_change"} <= rules)
            self.assertEqual(r["summary"]["crit"], 2)  # stuffing + security_tool_disabled
            self.assertGreaterEqual(r["summary"]["high"], 2)
            for inc in r["incidents"]:
                for a in inc["recommended_actions"]:
                    self.assertEqual(a["scope"], "perimetro_proprio_do_cliente")
                    self.assertNotIn("attack", a["action"])
                    self.assertNotIn("vpn", a["action"].lower())
                self.assertNotIn("203.0.113.200", json.dumps(inc["recommended_actions"]))
            self.assertIn("nenhum alvo externo", r["note"])

    def test_arquivo_inexistente_e_linhas_ruins(self):
        with self.assertRaises(SentinelError):
            analyze_events("Z:/nao/existe.jsonl")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ev.jsonl"
            p.write_text("{quebrado\n" + json.dumps({"sem": "type"}) + "\n", encoding="utf-8")
            r = analyze_events(p)
            self.assertEqual(r["events"], 0)
            self.assertEqual(r["invalid_total"], 2)
            self.assertEqual(r["summary"]["total"], 0)

    def test_store_ciclo_de_incidente(self):
        with tempfile.TemporaryDirectory() as td:
            store = SentinelStore(Path(td) / "inc.json")
            p = _events(Path(td) / "ev.jsonl", _base_rows())
            incs = store.save_incidents(analyze_events(p)["incidents"])
            self.assertEqual(len(store.list()), len(incs))
            self.assertEqual(len(store.list("crit") or store.list()), len(incs))
            one = store.list("open")[0]
            done = store.set_status(one["id"], "acknowledged")
            self.assertEqual(done["status"], "acknowledged")
            with self.assertRaises(SentinelError):
                store.set_status(one["id"], "inventado")
            with self.assertRaises(SentinelError):
                store.get("inc-fantasma")


class TestSentinelNoNucleo(unittest.TestCase):
    def _core(self, td):
        env = {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.update({k: v})
                                 for k, v in old.items()])
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        core._sentinel_store = SentinelStore(Path(td) / "inc.json")
        return core

    def test_handle_analyze_save_list(self):
        self.assertNotIn(P.SENTINEL, CLIENT_TYPES)  # admin-only no gateway
        with tempfile.TemporaryDirectory() as td:
            p = _events(Path(td) / "ev.jsonl", _base_rows())
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.SENTINEL,
                             "payload": {"action": "analyze", "path": str(p), "save": True}})
            self.assertTrue(r["ok"], r)
            self.assertGreater(r["payload"]["report"]["summary"]["total"], 0)
            r = core.handle({"v": 1, "id": 2, "type": P.SENTINEL,
                             "payload": {"action": "list_incidents"}})
            self.assertGreater(len(r["payload"]["incidents"]), 0)
            iid = r["payload"]["incidents"][0]["id"]
            r = core.handle({"v": 1, "id": 3, "type": P.SENTINEL,
                             "payload": {"action": "set_status", "id": iid,
                                         "status": "contained"}})
            self.assertEqual(r["payload"]["incident"]["status"], "contained")
            r = core.handle({"v": 1, "id": 4, "type": P.SENTINEL, "payload": {}})
            self.assertFalse(r["ok"])
            self.assertIn("acao desconhecida", r["payload"]["error"])

    def test_runtime_facade(self):
        with tempfile.TemporaryDirectory() as td:
            p = _events(Path(td) / "ev.jsonl", _base_rows()[:12])
            with RoachRuntime() as rk:
                out = rk.sentinel({"action": "analyze", "path": str(p)})
            self.assertEqual(out["report"]["summary"]["total"], 1)
            self.assertEqual(out["report"]["incidents"][0]["rule"], "brute_force")


if __name__ == "__main__":
    unittest.main()
