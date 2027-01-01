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
    python -m stark_ai.roach.trainer prepare <dataset.jsonl> [--holdout 0.15]
    python -m stark_ai.roach.trainer preflight --dataset <jsonl>

Ciclo completo do braco: prepare (dedup + split treino/holdout) ->
preflight (script/base/python/GPU/out) -> plan/create_job -> run_job
(dry-run padrao) -> job_status/tail_log (progresso do log HF) ->
cancel_job -> checkpoints (selecao pela avaliacao, nunca o ultimo padrao).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import threading
import uuid
from datetime import date, datetime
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


def _canonical_rows(path: str | os.PathLike) -> tuple[list[dict], dict]:
    """Le o JSONL e devolve linhas canonicas [user, assistant] unicas (1a ocorrencia)."""
    p = Path(path)
    if not p.is_file():
        raise TrainerError(f"dataset nao encontrado: {p}")
    if p.stat().st_size > MAX_DATASET_BYTES:
        raise TrainerError(f"dataset grande demais (>{MAX_DATASET_BYTES} bytes): {p.name}")
    rows: list[dict] = []
    seen: set[str] = set()
    invalid = duplicates = 0
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except Exception:
            invalid += 1
            continue
        ua = _user_assistant(row) if isinstance(row, dict) else None
        if ua is None or not ua[0] or not ua[1]:
            invalid += 1
            continue
        key = " ".join(ua[0].lower().split())
        if key in seen:
            duplicates += 1
            continue
        seen.add(key)
        rows.append({"messages": [{"role": "user", "content": ua[0]},
                                  {"role": "assistant", "content": ua[1]}]})
    return rows, {"invalid_total": invalid, "duplicates_removed": duplicates}


def prepare_dataset(path: str | os.PathLike, out_dir: str | os.PathLike | None = None,
                    holdout_frac: float = 0.15, seed: int = 42) -> dict:
    """Prepara o treino: deduplica, embaralha (seed fixa) e separa treino/holdout.

    Escreve train.jsonl e holdout.jsonl canonicos em out_dir (padrao:
    <dataset>_prepared ao lado do fonte). Nunca sobrescreve o arquivo fonte.
    """
    src = Path(path)
    rows, stats = _canonical_rows(src)
    if len(rows) < 2:
        raise TrainerError(f"dataset com {len(rows)} linha(s) unica(s): "
                           "prepare exige ao menos 2 para separar treino/holdout")
    frac = min(0.9, max(0.0, float(holdout_frac)))
    shuffled = list(rows)
    random.Random(int(seed)).shuffle(shuffled)
    n_hold = int(round(len(shuffled) * frac)) if frac > 0 else 0
    n_hold = min(max(1, n_hold), len(shuffled) - 1) if frac > 0 else 0
    holdout, train = shuffled[:n_hold], shuffled[n_hold:]
    dest = Path(out_dir) if out_dir else src.parent / f"{src.stem}_prepared"
    dest.mkdir(parents=True, exist_ok=True)
    train_path, hold_path = dest / "train.jsonl", dest / "holdout.jsonl"
    for target in (train_path, hold_path):
        if target.resolve() == src.resolve():
            raise TrainerError(f"out_dir sobrescreveria o dataset fonte: {target}")
    train_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train), encoding="utf-8")
    hold_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in holdout), encoding="utf-8")
    return {
        "ok": True,
        "source": str(src),
        "out_dir": str(dest),
        "train_path": str(train_path),
        "holdout_path": str(hold_path),
        "rows_in": stats["invalid_total"] + stats["duplicates_removed"] + len(rows),
        "valid": len(rows),
        "invalid_total": stats["invalid_total"],
        "duplicates_removed": stats["duplicates_removed"],
        "train": len(train),
        "holdout": len(holdout),
        "holdout_frac": frac,
        "seed": int(seed),
        "train_sha256": hashlib.sha256(train_path.read_bytes()).hexdigest(),
    }


def preflight(dataset: str | os.PathLike, base: str | None = None,
              out: str | None = None, epochs: float = 2.0, lr: float = 5e-5,
              seq: int = 1024) -> dict:
    """Checagem completa antes de treinar (script, base, python, GPU, saida).

    Nao executa treino nem carrega modelo: so filesystem + which(nvidia-smi).
    """
    checks: list[dict] = []

    def add(name: str, ok: bool, detail: str, warn_only: bool = False) -> None:
        checks.append({"name": name,
                       "status": "ok" if ok else ("warn" if warn_only else "fail"),
                       "detail": detail})

    try:
        plan = build_plan(dataset, base=base, epochs=epochs, lr=lr, seq=seq, out=out)
    except TrainerError as e:
        return {"ready": False,
                "checks": [{"name": "dataset", "status": "fail", "detail": str(e)}],
                "plan": None}
    rep = plan["report"]
    add("dataset", rep["valid"] > 0,
        f"{rep['valid']} validas, {rep['duplicates']} duplicadas, "
        f"{rep['invalid_total']} invalidas",
        warn_only=rep["duplicates"] > 0 or rep["invalid_total"] > 0)
    add("script", plan["script_found"],
        "scripts/train_qlora.py encontrado" if plan["script_found"]
        else "scripts/train_qlora.py ausente (pacote so-runtime nao treina)")
    base_path = Path(plan["base"])
    add("base", base_path.is_dir(), f"base em {base_path}")
    from ..config import ROOT
    venv_py = ROOT / ".venv-train" / "Scripts" / "python.exe"
    add("python_treino", venv_py.is_file(),
        f"{venv_py} disponivel" if venv_py.is_file()
        else f"sem .venv-train (fallback: {sys.executable})", warn_only=True)
    smi = shutil.which("nvidia-smi")
    add("gpu", bool(smi), f"nvidia-smi: {smi}" if smi
        else "nvidia-smi nao encontrado: treino com GPU tende a falhar aqui",
        warn_only=True)
    out_path = Path(plan["out"])
    ancestor = out_path if out_path.is_dir() else out_path.parent
    while not ancestor.exists() and ancestor.parent != ancestor:
        ancestor = ancestor.parent
    add("saida", os.access(ancestor, os.W_OK),
        f"saida {out_path} (ancestral gravavel: {ancestor})", warn_only=True)
    return {
        "ready": all(c["status"] != "fail" for c in checks),
        "checks": checks,
        "plan": {"dataset": plan["dataset"], "base": plan["base"],
                 "out": plan["out"], "epochs": plan["epochs"], "lr": plan["lr"],
                 "seq": plan["seq"], "total_steps": plan["total_steps"],
                 "steps_per_epoch": plan["steps_per_epoch"],
                 "save_steps": plan["save_steps"],
                 "thermal": plan["thermal"], "script_found": plan["script_found"],
                 "report": rep},
    }


_CKPT_RE = re.compile(r"checkpoint-(\d+)")


def list_checkpoints(out: str | os.PathLike) -> list[dict]:
    """Lista checkpoints de um diretorio de saida (selecao pela avaliacao)."""
    root = Path(out)
    if not root.is_dir():
        raise TrainerError(f"diretorio de checkpoints nao encontrado: {root}")
    items: list[dict] = []
    for child in root.iterdir():
        if not child.is_dir():
            continue
        m = _CKPT_RE.search(child.name)
        size = 0
        for dirpath, _dirs, files in os.walk(child):
            for f in files:
                try:
                    size += os.path.getsize(os.path.join(dirpath, f))
                except OSError:
                    pass
        try:
            modified = datetime.fromtimestamp(child.stat().st_mtime).isoformat(timespec="seconds")
        except OSError:
            modified = None
        items.append({
            "name": child.name, "path": str(child),
            "step": int(m.group(1)) if m else None,
            "has_adapter_config": (child / "adapter_config.json").is_file(),
            "size_bytes": size, "modified": modified,
        })
    return sorted(items, key=lambda c: (c["step"] is None, c["step"] or 0, c["name"]))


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
            "exit_code": None,
        }
        with self._lock:
            self._jobs[job["id"]] = job
            self._save()
        return job

    def _maybe_finish(self, job: dict) -> dict:
        """Se o processo do job terminou, promove running -> done/failed."""
        if job.get("status") != "running":
            return job
        proc = self._procs.get(job["id"])
        if proc is None:
            return job
        try:
            rc = proc.poll()
        except Exception:
            return job
        if not isinstance(rc, int):  # None = rodando; mocks nao-int ignorados
            return job
        job["status"] = "done" if rc == 0 else "failed"
        job["exit_code"] = rc
        job["updated_at"] = date.today().isoformat()
        with self._lock:
            self._save()
        return job

    refresh = _maybe_finish

    def get(self, ref: str) -> dict:
        ref = str(ref).strip().lower()
        for jid, job in self._jobs.items():
            if jid.lower() == ref or jid.lower().startswith(ref):
                return self._maybe_finish(job)
        raise TrainerError(f"job nao encontrado: {ref!r}")

    def list(self) -> list[dict]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: (j["created_at"], j["id"]))
        return [self._maybe_finish(j) for j in jobs]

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
        if job.get("status") == "running":
            raise TrainerError(f"job {job['id']} ja esta running (pid {job.get('pid')})")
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


    _LOSS_RE = re.compile(r"['\"]loss['\"]\s*:\s*['\"]?([0-9]*\.?[0-9]+)")
    _EPOCH_RE = re.compile(r"['\"]epoch['\"]\s*:\s*['\"]?([0-9]*\.?[0-9]+)")
    _STEP_RE = re.compile(r"(\d+)\s*/\s*(\d+)")

    def tail_log(self, ref: str, lines: int = 50) -> dict:
        job = self.get(ref)
        n = max(1, min(500, int(lines or 50)))
        path = job.get("log")
        tail: list[str] = []
        if path and Path(path).is_file():
            tail = Path(path).read_text(encoding="utf-8", errors="replace").splitlines()[-n:]
        return {"job_id": job["id"], "log": path, "log_exists": bool(path and Path(path).is_file()),
                "tail": tail}

    def job_status(self, ref: str, tail: int = 30) -> dict:
        """Status atual (com poll do processo) + progresso parseado do log HF."""
        job = self.get(ref)
        info = self.tail_log(job["id"], lines=tail)
        text = "\n".join(info["tail"])

        def last_float(rx):
            vals = rx.findall(text)
            return float(vals[-1]) if vals else None

        steps = self._STEP_RE.findall(text)
        step, total = (int(steps[-1][0]), int(steps[-1][1])) if steps else (None, None)
        return {
            "job": job,
            "running": job.get("status") == "running",
            "exit_code": job.get("exit_code"),
            "progress": {
                "loss": last_float(self._LOSS_RE),
                "epoch": last_float(self._EPOCH_RE),
                "step": step,
                "total_steps_log": total,
                "planned_steps": job.get("total_steps"),
                "percent": round(100.0 * step / total, 1) if step is not None and total else None,
                "thermal_pauses": text.count("[termico]"),
            },
            "log": info["log"],
            "log_exists": info["log_exists"],
            "log_tail": info["tail"],
        }

    def cancel_job(self, ref: str) -> dict:
        job = self.get(ref)
        if job.get("status") in ("done", "failed", "cancelled"):
            raise TrainerError(f"job {job['id']} ja esta {job['status']}: nada a cancelar")
        proc = self._procs.get(job["id"])
        if proc is not None and job.get("status") == "running":
            try:
                if proc.poll() is None:
                    proc.terminate()
                    try:
                        proc.wait(timeout=5)
                    except Exception:
                        try:
                            proc.kill()
                        except Exception:
                            pass
            except Exception:
                pass
        job["status"] = "cancelled"
        job["updated_at"] = date.today().isoformat()
        with self._lock:
            self._save()
        return job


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
    p_prep = sub.add_parser("prepare", help="deduplica e separa treino/holdout")
    p_prep.add_argument("dataset")
    p_prep.add_argument("--out-dir", default=None)
    p_prep.add_argument("--holdout", type=float, default=0.15)
    p_prep.add_argument("--seed", type=int, default=42)
    p_pre = sub.add_parser("preflight", help="checa dataset/script/base/python/GPU/saida")
    p_pre.add_argument("--dataset", required=True)
    p_pre.add_argument("--base", default=None)
    p_pre.add_argument("--out", default=None)
    p_pre.add_argument("--epochs", type=float, default=2.0)
    p_pre.add_argument("--lr", type=float, default=5e-5)
    p_pre.add_argument("--seq", type=int, default=1024)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "validate":
            report = validate_dataset(args.dataset)
            print(json.dumps(report, ensure_ascii=False, indent=2))
            return 0 if report["ok"] else 1
        if args.cmd == "prepare":
            result = prepare_dataset(args.dataset, out_dir=args.out_dir,
                                     holdout_frac=args.holdout, seed=args.seed)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0
        if args.cmd == "preflight":
            result = preflight(args.dataset, base=args.base, out=args.out,
                                epochs=args.epochs, lr=args.lr, seq=args.seq)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            return 0 if result["ready"] else 1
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
