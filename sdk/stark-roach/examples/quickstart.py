"""Exemplo minimo do SDK Roach (10 linhas uteis).

Local (nucleo em-processo, precisa do motor Stark acessivel):
    from stark_roach import local_runtime
    rk = local_runtime()
Remoto (gateway do braco nuvem):
    from stark_roach import remote_runtime
    rk = remote_runtime("http://127.0.0.1:8799", token="segredo")
"""
import sys

from stark_roach import RoachConfig, local_runtime, remote_runtime


def main() -> int:
    if "--remote" in sys.argv:
        rk = remote_runtime("http://127.0.0.1:8799")
    else:
        rk = local_runtime()
    rk.configure(RoachConfig(etoken_enabled=True, etoken_input_budget_tokens=4096))
    print("hello:", str(rk.hello())[:200])
    out = rk.infer(prompt="Explique juros compostos em 2 frases.",
                   on_token=lambda t, m, k: print(t, end="", flush=True))
    print(f"\n[modelo={out.model_id} modo={out.mode} etoken={out.etoken}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
