"""temp2 — vigia consentido do Roach (fase final).

Coleta LOCAL, por padrao nada sai da maquina:
- hardware (modelo de CPU/GPU/RAM) para telemetria agregada de pesquisa;
- contadores de uso (pedidos, tokens estimados, modelo, tempo) SEM conteudo;
- log rotativo legivel pelo usuario em logs/temp2.jsonl.

Envio: so com opt-in explicito (consentimento=True) via export_optin(),
e apenas para a STARK TECHNOLOGISE (painel interno). Conteudo de conversa,
nomes de arquivo, IPs e identificadores NUNCA entram no pacote.

Limite do plano gratuito: contador local transparente (free_daily_limit);
ao estourar, o nucleo responde com erro legivel — sem telemetria escondida.
"""
import json
import os
import time
from pathlib import Path

MAX_LOG_BYTES = 1_000_000
# Termo de consentimento versionado em docs/TEMP2_CONSENTIMENTO_v1.md.
CONSENT_VERSION = "1.0"


class Temp2:
    """Registra uso localmente; exporta so o que o usuario consentiu."""

    def __init__(self, log_dir: Path | None = None,
                 free_daily_limit: int = 200, consent: bool = False):
        from ..config import ROOT

        self.log_dir = Path(log_dir) if log_dir else ROOT / "logs"
        self.free_daily_limit = max(0, int(free_daily_limit))
        self.consent = bool(consent)
        self._events: list[dict] = []
        self._load_existing()

    def _load_existing(self) -> None:
        """Reconstrói o historico do log para o limite diario sobreviver a reinicio."""
        loaded: list[dict] = []
        for name in ("temp2.old.jsonl", "temp2.jsonl"):
            path = self.log_dir / name
            try:
                if not path.is_file():
                    continue
                with path.open("r", encoding="utf-8") as f:
                    for line in f:
                        try:
                            ev = json.loads(line)
                        except Exception:
                            continue
                        if isinstance(ev, dict) and ev.get("kind") == "infer":
                            loaded.append(ev)
            except OSError:
                continue
        # mantem apenas o mes corrente + hoje (limita memoria do log rotativo)
        month = time.strftime("%Y-%m", time.localtime())
        self._events = [e for e in loaded
                        if str(e.get("ts", "")).startswith(month)][-5000:]

    # ---------------- hardware (so modelo, nunca identificador) ----------------
    @staticmethod
    def hardware_summary(hw) -> dict:
        return {
            "cpu": str(hw.cpu)[:80],
            "cpu_threads": int(hw.cpu_threads),
            "ram_gb": round(float(hw.ram_gb), 1),
            "gpu": (str(hw.gpu_name)[:80] if hw.gpu_name else None),
            "vram_gb": (round(float(hw.vram_gb), 1) if hw.vram_gb else None),
            "cuda": bool(hw.cuda_available),
        }

    # ---------------- registro local ----------------
    def record(self, kind: str, model_id: str | None = None,
               tokens_est: int = 0, seconds: float = 0.0,
               ok: bool = True) -> None:
        ev = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime()),
              "kind": kind, "model": model_id or "",
              "tokens": int(tokens_est), "seconds": round(float(seconds), 3),
              "ok": bool(ok)}
        self._events.append(ev)
        self._append_file(ev)

    def _append_file(self, ev: dict) -> None:
        try:
            self.log_dir.mkdir(parents=True, exist_ok=True)
            path = self.log_dir / "temp2.jsonl"
            line = json.dumps(ev, ensure_ascii=False) + "\n"
            if path.exists() and path.stat().st_size > MAX_LOG_BYTES:
                path.replace(self.log_dir / "temp2.old.jsonl")
            with path.open("a", encoding="utf-8") as f:
                f.write(line)
        except Exception:
            pass  # telemetria quebrada nunca derruba o nucleo

    # ---------------- limite do gratuito (transparente) ----------------
    def today_count(self) -> int:
        """Inferencias bem-sucedidas hoje (falhas/bloqueios nao consomem cota)."""
        today = time.strftime("%Y-%m-%d", time.localtime())
        return sum(1 for e in self._events
                   if e.get("kind") == "infer" and e.get("ok") is True
                   and str(e.get("ts", "")).startswith(today))

    def free_remaining(self) -> int | None:
        if self.free_daily_limit <= 0:
            return None  # ilimitado
        return max(0, self.free_daily_limit - self.today_count())

    def check_free(self, limit_message: str | None = None) -> str | None:
        """None = pode; texto = motivo legivel do bloqueio."""
        rem = self.free_remaining()
        if rem is None or rem > 0:
            return None
        if limit_message:
            return limit_message
        return (f"limite gratuito de {self.free_daily_limit} pedidos/dia atingido "
                f"(temp2). Ative uma licenca do Roach para continuar sem esse limite.")

    # ---------------- agregacao mensal (pesquisa interna opt-in) ----------------
    def monthly_summary(self, hw) -> dict:
        month = time.strftime("%Y-%m", time.localtime())
        mine = [e for e in self._events
                if e.get("kind") == "infer" and str(e.get("ts", "")).startswith(month)]
        by_model: dict[str, int] = {}
        for e in mine:
            by_model[e.get("model") or "?"] = by_model.get(e.get("model") or "?", 0) + 1
        return {
            "month": month,
            "hardware": self.hardware_summary(hw),
            "requests": len(mine),
            "tokens_est": sum(e.get("tokens", 0) for e in mine),
            "errors": sum(1 for e in mine if not e.get("ok")),
            "by_model": by_model,
        }

    # ---------------- exportacao consentida (so STARK TECHNOLOGISE) ----------------
    def export_optin(self, hw) -> dict:
        """Pacote que o usuario pode revisar antes de enviar. Sem conteudo."""
        if not self.consent:
            raise PermissionError(
                "temp2 sem consentimento: ative em Configuracoes antes de exportar")
        return {"kind": "stark-temp2", "version": 1,
                "consent_version": CONSENT_VERSION,
                "summary": self.monthly_summary(hw)}

    def revoke(self) -> None:
        """Revoga o consentimento e apaga o log local."""
        self.consent = False
        self._events.clear()
        for name in ("temp2.jsonl", "temp2.old.jsonl"):
            try:
                (self.log_dir / name).unlink(missing_ok=True)
            except Exception:
                pass
