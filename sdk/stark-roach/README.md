# stark-roach SDK

Cliente do **Roach** — o runtime de orquestração de IA local-first da
STARK TECHNOLOGISE (protocolo `roach/1`). Com este SDK você coloca o Roach
na sua aplicação em 10 linhas, local ou remoto, sem trocar de contrato.

> Copyright STARK TECHNOLOGISE — todos os direitos reservados. A visibilidade
> pública deste repositório não concede licença de uso, cópia ou redistribuição.
> Distribuição comercial exige autorização escrita separada.

## Instalação

```powershell
python -m pip install ./sdk/stark-roach
```

## Local (núcleo em-processo)

O runtime `stark_ai` precisa estar instalado/acessível no caminho:

```python
from stark_roach import local_runtime, RoachConfig

rk = local_runtime()
rk.configure(RoachConfig(etoken_enabled=True, etoken_input_budget_tokens=4096))
out = rk.infer(prompt="Explique juros compostos em 2 frases.",
               on_token=lambda t, m, k: print(t, end=""))
print(out.etoken)  # {'before': ..., 'after': ..., 'saved_pct': ...}
```

## Remoto (braço nuvem)

Suba o gateway e aponte o cliente (token Bearer opcional):

```powershell
$env:ROACH_CLOUD_TOKEN="segredo"
python -m stark_ai.roach.cloud --port 8799
```

```python
from stark_roach import remote_runtime

rk = remote_runtime("http://127.0.0.1:8799", token="segredo",
                    retries=2, retry_delay_s=0.5)
print(rk.status()["loaded"])
out = rk.infer(messages=[{"role": "user", "content": "corrija: ..."}])
```

Chamadas HTTP sem streaming tentam novamente erros do gateway/SDK até
`retries` vezes, com backoff exponencial baseado em `retry_delay_s`; quando
disponível, `Retry-After` do gateway prevalece (espera limitada a 10 segundos).
Chamadas com `on_token` não são repetidas para evitar duplicar conteúdo já
transmitido.

## Registrar qualquer GGUF

```python
rk.register_model("meu-modelo", r"C:\modelos\meu.gguf", vram_gb=2.4, family="qwen2.5")
```

Id nativo nunca é sobrescrito; caminho precisa ser absoluto e `.gguf`.

## Exemplo completo

`examples/quickstart.py` — roda local ou com `--remote`.

### API em uma olhada

`hello()` · `status()` · `configure(RoachConfig)` · `register_model(...)` ·
`warm()` · `embed(texts)` · `infer(...) -> RoachResult` · `diagnose()` ·
`shutdown()` — o mesmo contrato no local e no remoto.
