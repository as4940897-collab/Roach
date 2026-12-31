# stark-roach SDK

Cliente do **Roach** — o runtime de orquestração de IA local-first da
STARK TECHNOLOGISE (protocolo `roach/1`). Com este SDK você coloca o Roach
na sua aplicação em 10 linhas, local ou remoto, sem trocar de contrato.

> Código privado da STARK TECHNOLOGISE — todos os direitos reservados.
> Este pacote é distribuído como binário/instalador; o uso segue os termos
> comerciais da Stark. Sem licença de cópia do código-fonte.

## Instalação

O SDK ainda **não está publicado no PyPI**. Use o wheel incluído no pacote
portátil/servidor (`sdk/stark_roach-1.0.0-py3-none-any.whl`) ou instale do
repositório local:

```powershell
pip install .\sdk\stark_roach-1.0.0-py3-none-any.whl
# ou, do repositório local:
pip install ./sdk/stark-roach
```

Requer Python >= 3.10, sem dependências externas.

## Remoto (braço nuvem) — recomendado para integrar servidores

No servidor, suba o gateway com token de admin (`ROACH_ADMIN_TOKEN`) e crie
uma chave de cliente/tenant (a chave aparece uma única vez):

```powershell
$env:PYTHONPATH = "src"
$env:ROACH_ADMIN_TOKEN = "segredo-de-admin-forte"
python -m stark_ai.roach.tenants add time-a --plan server --daily 1000
python -m stark_ai.roach.cloud --port 8799
```

No cliente, use a chave do tenant (não a de admin). O cliente pode
`HELLO/STATUS/INFER/EMBED/WARM/WEB_SEARCH`; `CONFIG`/registro de modelo/
diagnóstico/shutdown exigem a chave de admin:

```python
from stark_roach import remote_runtime, RoachConfig

rk = remote_runtime("http://127.0.0.1:8799", token="rk_time-a_...")
print(rk.status()["loaded"])
out = rk.infer(messages=[{"role": "user", "content": "corrija: ..."}])
print(out.content, out.etoken)
```

Token em `http://` fora do loopback é recusado pelo SDK: use `https://` (ou
proxy TLS) — o gateway também recusa bind externo sem TLS/proxy declarado.
Cota diária do tenant esgotada retorna `RoachError` com a mensagem clara.

## Local (núcleo em-processo)

Precisa do pacote `stark_ai` acessível no `PYTHONPATH` (`src/` do runtime
portátil/servidor ou do repositório). No app/zip portátil, rode com o
`runtime\python.exe` do próprio pacote:

```python
from stark_roach import local_runtime, RoachConfig

rk = local_runtime()
rk.configure(RoachConfig(etoken_enabled=True, etoken_input_budget_tokens=4096))
out = rk.infer(prompt="Explique juros compostos em 2 frases.",
               on_token=lambda t, m, k: print(t, end=""))
print(out.etoken)  # {'before': ..., 'after': ..., 'saved_pct': ...}
```

## e-token em modo sombra (piloto)

Para medir a economia sem alterar o tráfego enviado ao modelo:

```python
rk.configure(RoachConfig(etoken_shadow=True))
rk.infer(prompt="...")
print(rk.status()["etoken_shadow"])  # requests, before, after, saved_pct...
```

## Registrar qualquer GGUF (admin)

```python
# remote_runtime com a chave de admin; no servidor, ROACH_MODEL_ROOTS deve
# listar as raízes permitidas (o gateway recusa register_models sem allowlist).
rk.register_model("meu-modelo", r"C:\modelos\meu.gguf", vram_gb=2.4, family="qwen2.5")
```

Id nativo nunca é sobrescrito; caminho precisa ser absoluto, `.gguf` e dentro
de `ROACH_MODEL_ROOTS` quando configurado.

## Exemplo completo

`examples/quickstart.py` — roda local ou com `--remote`.

### API em uma olhada

`hello()` · `status()` · `configure(RoachConfig)` · `register_model(...)` ·
`warm()` · `embed(texts)` · `infer(...) -> RoachResult` · `diagnose()` ·
`shutdown()` — o mesmo contrato no local e no remoto.

### Licença e limites

O servidor sem licença opera no gratuito transparente (200 pedidos/dia por
núcleo). Licenças são tokens offline assinados (Ed25519) instalados no
servidor com `python -m stark_ai.roach.licensing --install <TOKEN>`; o estado
aparece em `STATUS`, `/health` e no painel `/ui`.
