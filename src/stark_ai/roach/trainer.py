"""Braco TREINADOR do Roach: prepara, planeja e registra treinos de IA.

Foco em quem treina modelos (o operador/Stark): valida dataset JSONL no
formato do train_qlora.py (messages [user, assistant]), deduplica, monta
a receita QLoRA com estimativa de passos/checkpoints e registra jobs de
treino (data/trainer_jobs.json). A execucao em si e' explicita
(run_job(execute=True)) e delega ao scripts/train_qlora.py do repo —
o runtime nunca dispara GPU sozinho por padrao.

Uso no nucleo: tipo TRAIN (admin-only no gateway). Direto:
    python -m stark_ai.roach.trainer validate <dataset.jsonl>
    python -m stark_ai.roach.trainer plan --dataset <jsonl> [--epochs 2 --lr 5e-5]
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import uuid
from datetime import date
from pathlib import Path

MAX_DATASET_BYTES = 64_000_000
BATCH = 1
GRAD_ACCUM = 8
JOB_STATUSES = ("queued", "running", "done", "failed", "paused", "cancelled")
_DEFAULT_SYSTEM = ("Voce e o Stark CyberCoder, especialista em codigo seguro defensivo. "
                   "Identifique a vulnerabilidade (com CWE), corrija com codigo completo e "
                   "explique em 1-2 frases por que a correcao funciona. Nunca crie malware, "
                   "exploits ou codigo para atacar sistemas.")


class TrainerError(ValueError):
    """Dataset/plano/job invalido (mensagem legivel, PT-BR)."""


def _user_assistant(row: dict) -> tuple[str, str] | None:
    msgs = row.get("messages")
    if not isinstance(msgs, list):
        return None
    users = [str(m.get("content") or "") for m in msgs
             if isinstance(m, dict) and m.get("role") == "user"]
    assts = [str(m.get("content") or "") for m in msgs
             if isinstance(m, dict) and m.get("role") == "assistant"]
    if not users or not assts:
        return None
    return users[0].strip(), assts[-1].strip()


def validate_dataset(path: str | os.PathLike) -> dict:
    """Valida o JSONL no formato do treino; devolve relatorio (nunca lanca por linha ruim)."""
    p = Path(path)
    if not p.is_file():
        raise TrainerError(f"dataset nao encontrado: {p}")
    if p.stat().st_size > MAX_DATASET_BYTES:
        raise TrainerError(f"dataset grande demais (>{MAX_DATASET_BYTES} bytes): {p.name}")
    valid, invalid = 0, []
    seen_users: set[str] = set()
    duplicates = 0
    total_chars = 0
    unique = 0
    for lineno, line in enumerate(
            p.read_text(encoding="utf-8", errors="replace").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception as e:
            invalid.append({"line": lineno, "error": f"JSON invalido: {e}"})
            continue
        ua = _user_assistant(row) if isinstance(row, dict) else None
        if ua is None:
            invalid.append({"line": lineno,
                            "error": "formato invalido (esperado messages [user, assistant])"})
            continue
        user, asst = ua
        if not user or not asst:
            invalid.append({"line": lineno, "error": "mensagem vazia"})
            continue
        valid += 1
        total_chars += len(user) + len(asst)
        key = " ".join(user.lower().split())
        if key in seen_users:
            duplicates += 1
        else:
            seen_users.add(key)
            unique += 1
    return {
        "ok": valid > 0 and not invalid,
        "path": str(p),
        "rows": valid + len(invalid),
        "valid": valid,
        "unique_users": unique,
        "duplicates": duplicates,
        "invalid": invalid[:20],
        "invalid_total": len(invalid),
        "total_chars": total_chars,
        "est_tokens": max(1, total_chars // 4),
    }


def estimate_steps(rows: int, epochs: float, grad_accum: int = GRAD_ACCUM) -> int:
    """Passos do HF Trainer: ceil(rows / (batch*accum)) por epoca."""
    per_epoch = math.ceil(max(1, rows) / (BATCH * max(1, grad_accum)))
    return int(per_epoch * float(epochs))


def build_plan(dataset: str | os.PathLike, base: str | None = None,
               epochs: float = 2.0, lr: float = 5e-5, seq: int = 1024,
               out: str | None = None, system: str | None = None,
               max_temp: int = 80, resume_below: int = 72) -> dict:
    """Receita de treino validada a partir do dataset (conta linhas validas)."""
    report = validate_dataset(dataset)
    if report["valid"] == 0:
        raise TrainerError(f"dataset sem nenhuma linha valida: {report['path']}")
    from ..config import ROOT
    steps_per_epoch = math.ceil(report["valid"] / (BATCH * GRAD_ACCUM))
    total_steps = estimate_steps(report["valid"], epochs)
    venv_py = ROOT / ".venv-train" / "Scripts" / "python.exe"
    py = str(venv_py) if venv_py.is_file() else sys.executable
    script = ROOT / "scripts" / "train_qlora.py"
    out_dir = out or str(ROOT / "models" / "adapters" / "stark-trainado")
    cmd = [py, str(script),
           "--data", str(dataset),
           "--out", str(out_dir),
           "--epochs", str(epochs), "--lr", str(lr), "--seq", str(seq),
           "--save-steps", str(max(1, steps_per_epoch // 2)),
           "--max-temp", str(max_temp), "--resume-below", str(resume_below)]
    if base:
        cmd += ["--base", str(base)]
    return {
        "dataset": str(dataset),
        "report": report,
        "base": base or str(ROOT / "models" / "hf" / "Qwen2.5-Coder-3B-Instruct"),
        "epochs": float(epochs), "lr": float(lr), "seq": int(seq),
        "batch": BATCH, "grad_accum": GRAD_ACCUM,
        "steps_per_epoch": steps_per_epoch, "total_steps": total_steps,
        "save_steps": max(1, steps_per_epoch // 2),
        "out": str(out_dir),
        "system": system or _DEFAULT_SYSTEM,
        "thermal": {"max_temp": int(max_temp), "resume_below": int(resume_below)},
        "command": cmd,
        "script_found": script.is_file(),
    }


class TrainerStore:
    """Registro duravel de jobs de treino (data/trainer_jobs.json)."""

    def __init__(self, path: str | os.PathLike | None = None):
        if path is None:
            from ..config import ROOT
            path = ROOT / "data" / "trainer_jobs.json"
        self.path = Path(path)
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._load()

    def _load(self) -> None:
        try:
            if self.path.is_file():
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("jobs"), dict):
                    self._jobs = raw["jobs"]
        except Exception:
            pass

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"jobs": self._jobs}, ensure_ascii=False, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def create_job(self, plan: dict, label: str = "") -> dict:
        job = {
            "id": f"job-{uuid.uuid4().hex[:8]}",
            "label": str(label or ""),
            "status": "queued",
            "created_at": date.today().isoformat(),
            "updated_at": date.today().isoformat(),
            "dataset": plan.get("dataset", ""),
            "base": plan.get("base", ""),
            "epochs": plan.get("epochs"), "lr": plan.get("lr"), "seq": plan.get("seq"),
            "out": plan.get("out", ""),
            "total_steps": plan.get("total_steps"),
            "save_steps": plan.get("save_steps"),
            "command": plan.get("command", []),
            "script_found": bool(plan.get("script_found")),
            "log": None,
            "pid": None,
        }
        with self._lock:
            self._jobs[job["id"]] = job
            self._save()
        return job

    def get(self, ref: str) -> dict:
        ref = str(ref).strip().lower()
        for jid, job in self._jobs.items():
            if jid.lower() == ref or jid.lower().startswith(ref):
                return job
        raise TrainerError(f"job nao encontrado: {ref!r}")

    def list(self) -> list[dict]:
        with self._lock:
            return sorted(self._jobs.values(), key=lambda j: (j["created_at"], j["id"]))

    def set_status(self, ref: str, status: str) -> dict:
        status = str(status).strip().lower()
        if status not in JOB_STATUSES:
            raise TrainerError(f"status invalido: {status!r} (use {list(JOB_STATUSES)})")
        job = self.get(ref)
        job["status"] = status
        job["updated_at"] = date.today().isoformat()
        with self._lock:
            self._save()
        return job

    def run_job(self, ref: str, execute: bool = False) -> dict:
        """Monta o comando; so executa (treino real/GPU) com execute=True explicito."""
        job = self.get(ref)
        cmd = list(job.get("command") or [])
        if not cmd:
            raise TrainerError(f"job {job['id']} sem comando montado")
        script = cmd[1] if len(cmd) > 1 else ""
        if not Path(script).is_file():
            raise TrainerError(
                "scripts/train_qlora.py nao encontrado neste pacote: use o plano "
                "no repo do Stark AI Engine (o runtime Roach nao treina sozinho).")
        if not execute:
            return {"job": job, "executed": False,
                    "command": cmd,
                    "note": "dry-run: nada foi executado. Para treinar de verdade, "
                            "chame run_job com execute=True (consome GPU)."}
        from ..config import ROOT
        logs = ROOT / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"train-{job['id']}.log"
        log_file = log_path.open("ab")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT)
        self._procs[job["id"]] = proc
        job["pid"] = proc.pid
        job["log"] = str(log_path)
        job["status"] = "running"
        job["updated_at"] = date.today().isoformat()
        with self._lock:
            self._save()
        return {"job": job, "executed": True, "command": cmd, "pid": proc.pid,
                "log": str(log_path)}


def main(argv: list[str] | None = None) -> int:
    """CLI: validate <dataset.jsonl> | plan --dataset <jsonl> [--epochs N --lr X]"""
    import argparse

    ap = argparse.ArgumentParser(prog="roach-trainer",
                                 description="Braco treinador do Roach (validar/planejar treinos)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_val = sub.add_parser("validate", help="valida um dataset JSONL de treino")
    p_val.add_argument("dataset")
    p_plan = sub.add_parser("plan", help="monta a receita de treino validada")
    p_plan.add_argument("--dataset", required=True)
    p_plan.add_argument("--base", default=None)
    p_plan.add_argument("--out", default=None)
    p_plan.add_argument("--epochs", type=float, default=2.0)
    p_plan.add_argument("--lr", type=float, default=5e-5)
    p_plan.add_argument("--seq", type=int, default=1024)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "validate":
            report = validate_dataset(args.dataset)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ok"] else 1
        plan = build_plan(args.dataset, base=args.base, out=args.out,
                          epochs=args.epochs, lr=args.lr, seq=args.seq)
        print(json.dumps({k: v for k, v in plan.items() if k != "report"},
                         ensure_ascii=False, indent=2))
        print(f"dataset: {plan['report']['valid']} linhas validas, "
              f"{plan['report']['duplicates']} duplicadas | passos estimados: "
              f"{plan['total_steps']} (save a cada {plan['save_steps']})", file=sys.stderr)
        return 0
    except TrainerError as e:
        print(f"[roach-trainer] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
