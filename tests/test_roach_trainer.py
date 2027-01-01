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
                                    list_checkpoints, preflight,
                                    prepare_dataset, validate_dataset)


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


class _FakeProc:
    def __init__(self, rc=None):
        self._rc = rc
        self.pid = 777
        self.terminated = False

    def poll(self):
        return self._rc

    def terminate(self):
        self.terminated = True
        self._rc = -15

    def wait(self, timeout=None):
        return self._rc

    def kill(self):
        self._rc = -9


class TestPreparePreflight(unittest.TestCase):
    def test_prepare_dedup_split_deterministico(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 20)
            lines = p.read_text(encoding="utf-8").splitlines()
            lines.append(lines[0])  # duplicado
            lines.append("{quebrado")
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            orig = p.read_bytes()
            r1 = prepare_dataset(p, holdout_frac=0.25, seed=42)
            r2 = prepare_dataset(p, holdout_frac=0.25, seed=42)
            self.assertEqual(r1["train"] + r1["holdout"], 20)
            self.assertEqual(r1["holdout"], 5)
            self.assertEqual(r1["duplicates_removed"], 1)
            self.assertEqual(r1["invalid_total"], 1)
            self.assertEqual(r1["train_sha256"], r2["train_sha256"])  # deterministico
            self.assertEqual(p.read_bytes(), orig)  # fonte intacto
            train_rows = [json.loads(l) for l in
                          Path(r1["train_path"]).read_text(encoding="utf-8").splitlines()]
            self.assertTrue(all(len(r["messages"]) == 2 for r in train_rows))

    def test_prepare_recusa_poucas_linhas(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 1)
            with self.assertRaises(TrainerError):
                prepare_dataset(p)

    def test_preflight_estrutura(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 16)
            base = Path(td) / "base"; base.mkdir()
            r = preflight(p, base=str(base))
            names = {c["name"]: c["status"] for c in r["checks"]}
            self.assertEqual(names["dataset"], "ok")
            self.assertEqual(names["script"], "ok")
            self.assertEqual(names["base"], "ok")
            self.assertIn(names["gpu"], ("ok", "warn"))
            self.assertTrue(r["ready"])
            self.assertEqual(r["plan"]["total_steps"], 4)
            r2 = preflight("Z:/nao/existe.jsonl")
            self.assertFalse(r2["ready"])
            self.assertEqual(r2["checks"][0]["status"], "fail")

    def test_list_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "adapters"; out.mkdir()
            for name in ("checkpoint-62", "checkpoint-31", "final"):
                d = out / name; d.mkdir()
                if name.startswith("checkpoint"):
                    (d / "adapter_config.json").write_text("{}", encoding="utf-8")
            ck = list_checkpoints(out)
            self.assertEqual([c["step"] for c in ck], [31, 62, None])
            self.assertTrue(ck[1]["has_adapter_config"])
            with self.assertRaises(TrainerError):
                list_checkpoints(Path(td) / "nada")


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

    def test_status_progresso_poll_e_cancel(self):
        with tempfile.TemporaryDirectory() as td:
            store = TrainerStore(Path(td) / "jobs.json")
            p = _ds(Path(td) / "d.jsonl", 8)
            job = store.create_job(build_plan(p), label="monitor")
            log = Path(td) / "train.log"
            log.write_text(
                "dataset: 8 exemplos | seq<=1024\n"
                "{'loss': 1.2345, 'epoch': 0.5}\n"
                " 20%|██        | 1/5 [00:10<00:40]\n"
                "[termico] GPU a 85°C > 80°C — pausando ate <72°C\n", encoding="utf-8")
            job["log"] = str(log)
            store.set_status(job["id"], "running")
            store._procs[job["id"]] = _FakeProc(rc=None)
            st = store.job_status(job["id"])
            self.assertTrue(st["running"])
            self.assertEqual(st["progress"]["loss"], 1.2345)
            self.assertEqual(st["progress"]["epoch"], 0.5)
            self.assertEqual(st["progress"]["step"], 1)
            self.assertEqual(st["progress"]["total_steps_log"], 5)
            self.assertEqual(st["progress"]["percent"], 20.0)
            self.assertEqual(st["progress"]["thermal_pauses"], 1)
            with self.assertRaises(TrainerError):  # ja rodando: nao relanca
                store.run_job(job["id"])
            fake = _FakeProc(rc=None)
            store._procs[job["id"]] = fake
            cancelled = store.cancel_job(job["id"])
            self.assertEqual(cancelled["status"], "cancelled")
            self.assertTrue(fake.terminated)
            with self.assertRaises(TrainerError):
                store.cancel_job(job["id"])
            # poll vira done/failed sozinho
            job2 = store.create_job(build_plan(p), label="fim")
            store.set_status(job2["id"], "running")
            store._procs[job2["id"]] = _FakeProc(rc=0)
            self.assertEqual(store.job_status(job2["id"])["job"]["status"], "done")
            self.assertEqual(store.get(job2["id"])["exit_code"], 0)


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

    def test_handle_prepare_preflight_status_cancel_checkpoints(self):
        with tempfile.TemporaryDirectory() as td:
            p = _ds(Path(td) / "d.jsonl", 20)
            core = self._core(td)
            r = core.handle({"v": 1, "id": 1, "type": P.TRAIN,
                             "payload": {"action": "prepare", "dataset": str(p),
                                         "holdout_frac": 0.2}})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["payload"]["prepared"]["holdout"], 4)
            out_adapters = Path(td) / "ad"; ck = out_adapters / "checkpoint-31"
            ck.mkdir(parents=True); (ck / "adapter_config.json").write_text("{}", encoding="utf-8")
            r = core.handle({"v": 1, "id": 2, "type": P.TRAIN,
                             "payload": {"action": "checkpoints", "path": str(out_adapters)}})
            self.assertTrue(r["ok"], r)
            self.assertEqual(r["payload"]["checkpoints"][0]["step"], 31)
            r = core.handle({"v": 1, "id": 3, "type": P.TRAIN,
                             "payload": {"action": "create_job", "dataset": str(p)}})
            jid = r["payload"]["job"]["id"]
            r = core.handle({"v": 1, "id": 4, "type": P.TRAIN,
                             "payload": {"action": "job_status", "id": jid}})
            self.assertTrue(r["ok"], r)
            self.assertFalse(r["payload"]["running"])
            r = core.handle({"v": 1, "id": 5, "type": P.TRAIN,
                             "payload": {"action": "cancel_job", "id": jid}})
            self.assertEqual(r["payload"]["job"]["status"], "cancelled")
            r = core.handle({"v": 1, "id": 6, "type": P.TRAIN,
                             "payload": {"action": "preflight", "dataset": str(p)}})
            self.assertTrue(r["ok"], r)
            self.assertIn("checks", r["payload"]["preflight"])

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
