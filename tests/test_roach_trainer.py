"""Braco TREINADOR do Roach: validar dataset, plano, jobs e dispatch TRAIN."""
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from stark_ai.hardware import Hardware                       # noqa: E402
from stark_ai.roach import protocol as P                     # noqa: E402
from stark_ai.roach.cloud import CLIENT_TYPES                # noqa: E402
from stark_ai.roach.core import RoachCore                    # noqa: E402
from stark_ai.roach.runtime import RoachRuntime              # noqa: E402
from stark_ai.roach.trainer import (TrainerError, TrainerStore,  # noqa: E402
                                    build_plan, estimate_steps,
                                    validate_dataset)


def _ds(path: Path, n: int = 24) -> Path:
    rows = []
    for i in range(n):
        rows.append({"messages": [{"role": "user", "content": f"pergunta {i}"},
                                  {"role": "assistant", "content": f"resposta {i}"}]})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


class TestValidacaoEPlano(unittest.TestCase):
    def test_validate_conta_validos_dupes_e_invalidos(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 3)
            lines = p.read_text(encoding="utf-8").splitlines()
            lines.append(lines[0])                      # duplicado
            lines.append("{json quebrado")
            lines.append(json.dumps({"messages": [{"role": "user", "content": "x"}]}))
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            r = validate_dataset(p)
            self.assertEqual(r["valid"], 4)
            self.assertEqual(r["unique_users"], 3)
            self.assertEqual(r["duplicates"], 1)
            self.assertEqual(r["invalid_total"], 2)
            self.assertFalse(r["ok"])

    def test_validate_inexistente(self):
        with self.assertRaises(TrainerError):
            validate_dataset("Z:/nao/existe.jsonl")

    def test_estimate_steps(self):
        self.assertEqual(estimate_steps(487, 2.0), 122)   # igual ao treino cc1-v2 real
        self.assertEqual(estimate_steps(16, 1.0), 2)

    def test_build_plan(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 24)
            plan = build_plan(p, epochs=2.0, lr=5e-5)
            self.assertEqual(plan["steps_per_epoch"], 3)
            self.assertEqual(plan["total_steps"], 6)
            self.assertEqual(plan["save_steps"], 1)
            self.assertTrue(plan["script_found"])
            self.assertIn("train_qlora.py", plan["command"][1])
            self.assertIn("--data", plan["command"])


class TestJobs(unittest.TestCase):
    def test_crud_dryrun_e_execute_mockado(self):
        with tempfile.TemporaryDirectory() as td:
            store = TrainerStore(Path(td) / "jobs.json")
            p = _ds(Path(td) / "d.jsonl", 8)
            plan = build_plan(p)
            job = store.create_job(plan, label="teste")
            self.assertEqual(job["status"], "queued")
            self.assertEqual(len(store.list()), 1)
            # dry-run: nao executa nada
            r = store.run_job(job["id"], execute=False)
            self.assertFalse(r["executed"])
            self.assertEqual(store.get(job["id"])["status"], "queued")
            # execute com Popen mockado: nao roda treino real no teste
            fake_proc = MagicMock(pid=4242)
            with patch("stark_ai.roach.trainer.subprocess.Popen",
                       return_value=fake_proc) as popen:
                r2 = store.run_job(job["id"], execute=True)
            self.assertTrue(r2["executed"])
            self.assertEqual(r2["pid"], 4242)
            self.assertEqual(store.get(job["id"])["status"], "running")
            popen.assert_called_once()
            with self.assertRaises(TrainerError):
                store.set_status(job["id"], "inventado")
            with self.assertRaises(TrainerError):
                store.get("job-fantasma")


class TestTrainerNoNucleo(unittest.TestCase):
    def _core(self, td):
        env = {"ROACH_LICENSE_PATH": str(Path(td) / "sem.txt")}
        old = {k: os.environ.get(k) for k in env}
        os.environ.update(env)
        self.addCleanup(lambda: [os.environ.pop(k, None) if v is None else os.environ.update({k: v})
                                 for k, v in old.items()])
        core = RoachCore(Hardware("fake", 8, 16.0, None, None, False))
        core._trainer_store = TrainerStore(Path(td) / "jobs.json")
        return core

    def test_handle_validate_plan_create_list(self):
        self.assertNotIn(P.TRAIN, CLIENT_TYPES)  # admin-only no gateway
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 16)
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.TRAIN,
                             "payload": {"action": "validate", "path": str(p)}})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["payload"]["report"]["valid"], 16)
            r = core.handle({"v": 1, "id": 2, "type": P.TRAIN,
                             "payload": {"action": "plan", "dataset": str(p),
                                         "epochs": 2, "lr": 5e-5}})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["payload"]["plan"]["total_steps"], 4)
            r = core.handle({"v": 1, "id": 3, "type": P.TRAIN,
                             "payload": {"action": "create_job", "dataset": str(p),
                                         "label": "smoke"}})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["payload"]["job"]["status"], "queued")
            r = core.handle({"v": 1, "id": 4, "type": P.TRAIN,
                             "payload": {"action": "run_job",
                                         "id": r["payload"]["job"]["id"]}})
            self.assertTrue(r["ok"], r)
            self.assertFalse(r["payload"]["executed"])  # dry-run por padrao
            r = core.handle({"v": 1, "id": 5, "type": P.TRAIN,
                             "payload": {"action": "list_jobs"}})
            self.assertEqual(len(r["payload"]["jobs"]), 1)

    def test_handle_erros_legiveis(self):
        with tempfile.TemporaryDirectory() as td:
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.TRAIN, "payload": {}})
            self.assertFalse(r["ok"])
            self.assertIn("acao desconhecida", r["payload"]["error"])
            r = core.handle({"v": 1, "id": 2, "type": P.TRAIN,
                             "payload": {"action": "validate"}})
            self.assertFalse(r["ok"])
            self.assertIn("path", r["payload"]["error"])

    def test_runtime_facade(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 8)
            with RoachRuntime() as rk:
                out = rk.trainer({"action": "validate", "path": str(p)})
            self.assertEqual(out["report"]["valid"], 8)


if __name__ == "__main__":
    unittest.main()
