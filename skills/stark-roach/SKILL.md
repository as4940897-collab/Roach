---
name: stark-roach
description: Use the Stark Roach runtime/orchestrator (roach/1) for local-first LLM inference — model budgeting by VRAM/RAM, GGUF plug-ins, embeddings, warm-up, thermal/quiet mode, e-token context economy (including shadow mode), temp2 free-tier limits, offline licensing, and the HTTP gateway with admin/tenant roles. Use whenever running local models, economizing tokens, registering a GGUF, integrating the stark-roach SDK, or diagnosing a local model server.
metadata:
  opencode/autoinvoke: true
---

# Stark Roach — orquestrar IA local com o runtime Roach

Skill do **Roach** (STARK TECHNOLOGISE): o runtime que decide *qual* modelo
roda, *quando* carrega/descarrega, *quanto* contexto viaja e *com que custo*
— local no PC do usuário ou num servidor, pelo mesmo protocolo `roach/1`.
Modelos/motores (GGUF, llama.cpp) são **plug-ins**: o Roach não embute IA.

## 1. Comece sempre pelo HELLO

Antes de inferir, pergunte ao núcleo o que a máquina aguenta:

```python
from stark_roach import local_runtime

rk = local_runtime()          # núcleo em-processo (precisa de stark_ai no PYTHONPATH)
caps = rk.hello()             # hardware, budget_gb, perfil, modelos baixados, license
print(rk.status())            # residentes/VRAM, circuitos, license, etoken_shadow
```

Remoto (gateway `python -m stark_ai.roach.cloud --port 8799`):

```python
from stark_roach import remote_runtime
rk = remote_runtime("http://127.0.0.1:8799", token="rk_<tenant>_<segredo>")
```

- Token em `http://` **fora do loopback é recusado** — use `https://` ou proxy TLS.
- Sem token configurado o gateway local é aberto (uso na própria máquina); em
  rede, use sempre token. Nunca exponha segredo em log, commit ou resposta.

## 2. Inferir e embutir

```python
out = rk.infer(prompt="Explique juros compostos em 2 frases.",
               on_token=lambda t, m, k: print(t, end=""))
print(out.content, out.model_id, out.mode, out.etoken)  # before/after/saved_pct
vecs = rk.embed(["texto para vetorizar"])
rk.warm(model_id="fast-1.5b")   # pré-aquece em background; não expulsa residentes
```

- `model_id=None` roteia sozinho; `think=None` = automático Ágil/Profundo.
- Erros voltam legíveis (`RoachError` com a mensagem do núcleo) — repasse o
  motivo ao usuário; não invente diagnóstico.
- O orçamento de VRAM/RAM expulsa o menos usado (LRU/TTL): não tente manter
  tudo residente nem rode cargas pesadas sem autorização do dono da máquina.

## 3. e-token: economize sem cegar o modelo

Combine com a skill `e-token`. No Roach, pilote em duas fases:

```python
rk.configure(RoachConfig(etoken_shadow=True))   # 1) SOMBRA: mede sem alterar o tráfego
rk.infer(prompt="...")                           #    -> rk.status()["etoken_shadow"]
rk.configure(RoachConfig(etoken_enabled=True))   # 2) liga de verdade, se a medição aprovar
```

Kill switch imediato: `etoken_enabled=False` (ou `ROACH_ETOKEN=0`). Os números
de `before/after/saved_pct` são **estimativa** do compressor — só os afirme
como medição quando vierem de um benchmark no mesmo cenário.

## 4. Papéis no gateway (admin × tenant)

| Chave | Pode | Não pode |
|---|---|---|
| **Admin** (`ROACH_ADMIN_TOKEN`) | `CONFIG`, registrar modelo, `DIAGNOSE`, `SHUTDOWN`, `GET /metrics` | — |
| **Cliente/tenant** (`rk_<tenant>_<segredo>`) | `HELLO`, `STATUS`, `INFER`, `EMBED`, `WARM`, `WEB_SEARCH` | `CONFIG`/`DIAGNOSE`/`SHUTDOWN` (403) |

- Chaves de tenant: `python -m stark_ai.roach.tenants add <tenant> --daily N`
  (aparece uma vez; o disco guarda só o SHA-256). Cota diária esgotada volta
  com mensagem clara — avise o usuário, não tente contornar com outra chave.
- `401` = sem/inválido; `403` = papel insuficiente; `429` = gateway ocupado
  (respeite o `Retry-After`; o SDK já faz backoff).

## 5. Registrar um GGUF (só admin, só com allowlist)

```python
rk.register_model("meu-modelo", r"C:\modelos\meu.gguf", vram_gb=2.4, family="qwen2.5")
```

No servidor, `ROACH_MODEL_ROOTS` (ou `model_roots` na config) precisa listar a
raiz permitida — sem allowlist o gateway recusa (400). Caminho deve ser
absoluto, `.gguf` e dentro da raiz; id nativo/existente nunca é sobrescrito.

## 6. Licença e limite gratuito

- Sem licença válida: plano gratuito transparente — **200 pedidos/dia**
  (contador local em `logs/temp2.jsonl`, visível no painel `/ui`).
  `ROACH_FREE_DAILY_LIMIT=0` **não** libera ilimitado (cai em 200).
- Licença paga = token offline assinado `STARK1...` instalado com
  `python -m stark_ai.roach.licensing --install <TOKEN>` (`--show` confere);
  o núcleo recarrega sozinho ao mudar o arquivo. Estado em `hello()`/`status()`
  (`license.plan`, `daily_limit`, `reason`).
- Bind externo exige licença com `server_allowed` + token de admin + TLS
  (`--tls-cert/--tls-key`) ou proxy TLS declarado (`--behind-tls-proxy`).

## 7. Web é opt-in duplo — nunca ligue sozinho

Pesquisa web exige **as duas** chaves: núcleo ligado (`web_enabled`) **e**
consentimento explícito por pedido. Sem as duas, o Roach responde sem tocar
na rede. Não ative web, `register_model`, `shutdown` nem `diagnose(repair=True)`
sem o usuário pedir.

## 8. Diagnóstico rápido

`rk.diagnose()` resume: servidores mortos, pressão de memória, térmico,
bateria, disco, circuitos abertos e modelos não baixados. Para **código**
(arquivo/pasta), use o **Roach Guardian** (`rk.guardian_audit(path)` /
skill `roach-guardian`): auditoria de segurança com críticos primeiro e só
correções mecânicas seguras automáticas. Ordem prática:
modelo ausente → aponte/baixe o GGUF (plug-in); circuito aberto → aguarde/
troque de modelo; térmico → modo eco (`set_eco_default(True)`); quota →
licença/cota do tenant. `/health` (autenticado) e `/metrics` (admin) mostram
licença, `free_remaining` e contadores sem conteúdo de conversa.

## Regras que não se contornam

1. Respeite o orçamento de hardware e o `policy` do núcleo (CONFIG só aceita
   chaves/valores conhecidos) — erro legível é o comportamento certo.
2. Nada de telemetria escondida: temp2 é local e consentido (`export_optin`
   só com consentimento ativo, termo v1.0 em `docs/TEMP2_CONSENTIMENTO_v1.md`).
3. Nenhuma alegação de economia/energia sem medição no mesmo cenário.
4. Código-fonte do Roach é privado (STARK TECHNOLOGISE) — use o SDK/wheel e o
   gateway, não copie o runtime para dentro do seu projeto.
