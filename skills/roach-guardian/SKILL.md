---
name: roach-guardian
description: Security guardian for AI-written code. Audit every file you create or change with the Roach Guardian (static scanner in the Stark Roach runtime), fix critical findings first, apply only safe mechanical fixes automatically, escalate manual fixes (hardcoded secrets, shell=True, eval/exec, pickle, SQL injection, unsafe YAML/SSL, debug/bind/CORS), re-audit and test, and report what remains. Use whenever generating or editing code, reviewing AI-produced code, hardening a release, or asked to audit/fix security problems.
metadata:
  opencode/autoinvoke: true
---

# Roach Guardian — auditar e corrigir código de IA

Skill do **Roach Guardian** (braço de cibersegurança do Roach,
STARK TECHNOLOGISE). Papel: **auditor + corretor**. Toda IA de código que
escreve/altera código roda o Guardian sobre o que tocou, corrige o que é
seguro corrigir, escala o resto com instrução precisa — e só conclui com
re-auditoria limpa ou com os manuais explicitamente reportados.

Princípio: **código gerado não é confiável por padrão.** Velocidade de
geração não dispensa auditoria; "funcionou na minha máquina" não é prova.

## 1. Fluxo obrigatório (nesta ordem)

1. **Inventariar** — liste os arquivos criados/alterados e os vizinhos
   diretos (mesmo módulo/rota). Audite o diff, não só o arquivo bonito.
2. **Auditar (dry-run)** — sempre sem aplicar primeiro:

```python
from stark_roach import local_runtime
rk = local_runtime()                      # ou o RoachRuntime do seu projeto
r = rk.guardian_audit(r"C:\projeto\src")  # arquivo ou pasta
print(r["summary"])                       # crit/warn/fixed/totais
for f in r["findings"]:
    print(f["level"], f["file"], f["line"], f["rule"], f["message"])
```

CLI equivalente (exit 1 se houver crítico, 2 se caminho inválido):
`python -m stark_ai.roach.guardian <arquivo|pasta>`.
No gateway remoto, `GUARDIAN` é **admin-only** — use chave de admin, nunca
a de cliente/tenant, e nunca token em `http://` fora do loopback.

3. **Corrigir críticos primeiro**, depois warn. Aplique as correções
   mecânicas seguras (`apply_fixes=True` / `--apply`) **só no escopo pedido**
   e revise o diff (`git diff`) logo em seguida.
4. **Re-auditar e testar** — rode o Guardian de novo + a suíte do projeto.
   Achado que some sem correção real deve ser explicado (falso positivo
   documentado), nunca apenas silenciado.
5. **Reportar** — resumo final no formato da seção 5.

## 2. O que o Guardian corrige sozinho (e só isso)

| Regra | Correção automática |
|---|---|
| `verify=False` | `verify=True` (nunca o contrário) |
| `create_unverified_context()` | `create_default_context()` |
| `debug=True` / `DEBUG=True` | `debug=False` |

Se a correção automática quebra um teste (ex.: certificado de laboratório),
**reverta e escale** — não desligue a verificação para fazer passar.

## 3. O que é manual (você corrige, o Guardian só aponta)

| Achado | Correção correta |
|---|---|
| Segredo/token em texto claro | Mova para env/cofre **e rotacione** o valor (apagar a linha não limpa histórico/log). Nunca cole o segredo na resposta — trate qualquer trecho como `***` |
| Chave privada no repo | Remogue do working tree e do histórico, rotacione, adicione ao `.gitignore` |
| `shell=True` / `os.system("..."+x)` | `subprocess` com **lista** de argumentos, `shell=False`, entrada validada |
| `eval`/`exec` sobre texto | Parser seguro, tabela explícita de comandos ou AST com allowlist |
| `pickle.loads` | Formato de dados (`json`/binário validado); nunca deserializar entrada não confiável |
| SQL com f-string/`.format` | Parâmetros ligados (`?`/`%s`) sempre — nem com dado "confiável" |
| `yaml.load` sem SafeLoader | `yaml.safe_load` |
| `hashlib.md5/sha1` | Se protege segredo/senha: `hashlib.sha256`+ ou bcrypt/argon2. Se é só checksum: documente |
| `random.*` p/ token/id | Módulo `secrets` (`secrets.token_urlsafe`, `secrets.choice`) |
| `0.0.0.0` sem proteção | Loopback, ou token + TLS declarado (padrão Roach Servidor) |
| CORS `*` | Origens confiáveis explícitas |

## 4. Regras absolutas do Guardian

1. **Nunca imprima, comite ou envie um segredo real.** Achados do Guardian já
   vêm redigidos (`***`); se você vir um segredo no código, não o repita —
   diga só "segredo na linha N, regra X, rotacionar".
2. **Nunca desative uma proteção para o código rodar** (TLS verify, auth,
   policy do Roach). Corrija a causa (CA, credencial, allowlist).
3. **Nunca suprima achado sem justificativa escrita** no relatório (regra,
   motivo, risco aceito por quem?).
4. **Escopo é o do pedido.** `--apply` só nos arquivos auditados; nada de
   "já que estava aqui" em repo alheio sem autorização.
5. **Auditoria estática não é prova de segurança.** O Guardian é regex por
   linha, stdlib: ele pega o perigoso comum, mas não substitui revisão
   humana, testes dinâmicos, análise de dependências ou pentest. Não afirme
   "código seguro" — afirme o que foi auditado, com o resumo.
6. Falsos positivos acontecem (ex.: `md5` de checksum inofensivo): corrija a
   classificação com evidência, não com pressa.

## 5. Relatório final obrigatório

```text
Roach Guardian
escopo: <arquivos/pastas auditados>
achados: <crit> criticos, <warn> warn (regras: ...)
corrigidos automaticamente: <n> (verify/debug/SSL)
corrigidos manualmente: <lista curta por regra/arquivo>
restantes: <críticos/warn que ficam, com motivo e dono da decisão>
segredos: <nenhum | encontrados em arquivo:linha — ROTACIONAR (sem colar o valor)>
verificação: re-auditoria=<resumo> testes=<suíte/resultado>
```

Sem essa seção, a tarefa de código **não** está concluída.

## 6. Limites conhecidos (honestidade do Guardian)

- Cobre 16 regras de padrão perigoso; não entende fluxo de dados, taint
  completo, nem vulnerabilidades de dependências instaladas.
- Arquivos >512 KB, binários e extensões fora da lista são recusados com
  mensagem legível; pastas ignoram `.git`, venvs, `node_modules`, `dist`,
  `build` e `__pycache__` (máx. 200 arquivos por auditoria de pasta).
- Segredo antigo em histórico git continua vazado mesmo após o fix no
  arquivo — por isso **rotacionar** é parte da correção, não opcional.
