---
name: e-token v2 (Roach)
description: Pilot-style context compression for LLMs that saves input tokens without losing capability — classify the task, protect system/guards/code/current request, preserve numbers/URLs/paths/constants as anchors, add a short pilot briefing with preserved facts, and veto compression on literal-risk tasks. Use whenever a prompt/context is long or costly, or when asked to economize tokens or fit content into a context window.
metadata:
  opencode/autoinvoke: true
---

# e-token — economizar tokens SEM lesar a capacidade da IA

Skill do braço **e-token do Roach** (STARK TECHNOLOGISE). Promessa central:
**economia com perda zero de capacidade por construção.** Se você não pode
garantir perda zero numa passagem, **não comprima** — prefira o contexto
inteiro a uma resposta degradada.

Motor de referência (verdade do método): `src/stark_ai/roach/etoken.py`.
Estas instruções espelham esse motor para uso manual por qualquer IA.

## Garantias (inegociáveis)

1. **Sistema e guardas intactos.** Mensagens `system` e qualquer mensagem com
   regra/segurança (“nunca”, “proibido”, “deve”, senha, token, instrução…)
   são **protegidas** — nunca cortadas, nunca resumidas.
2. **Pedido atual intacto.** As últimas `keep_recent` (padrão 2) mensagens —
   incluindo a pergunta nova — ficam verbatim.
3. **Código intacto.** Blocos ``` ``` ``` são preservados inteiros sempre que
   o orçamento permitir; o corte cai na prosa ao redor.
4. **Âncoras verbatim.** Números, URLs, caminhos de arquivo, hashes,
   constantes (`CWE-89`, `INT_MAX`) e trechos entre crases são coletados e
   reanexados como `[e-token ancoras: ...]` — fato exato não se pede para a
   IA “resumir”, se preserva.
5. **Piso de retenção.** Nenhuma mensagem perde mais de **70%** numa rodada.
   Se o orçamento exige mais que isso, entregue o excesso **sem comprimir**
   e avise: capacidade manda no teto.
6. **Corte marcado e reversível.** Toda omissão leva o marcador
   `[... e-token: trecho omitido para economizar tokens ...]`. Nada some em silêncio.
7. **Assunto sempre visível.** O pedido atual recebe, no topo, uma linha:
   `[e-token] Assunto: <1ª fala do usuário> | temas: <3–4 palavras-chave>`.
8. **Economia auditável.** Reporte `antes -> depois tokens (−X%)` e nº de
   mensagens comprimidas. Estimativa é estimativa — diga isso; nunca
   invente números de economia nem de capacidade preservada.

## Piloto de geração (v2 — o e-token conduz, não só corta)

1. **Classifique a tarefa** pelo pedido atual: `calculo` / `codigo` /
   `geracao` / `geral` / `risco`. Marcadores de risco (citação literal,
   diff, número exato, hash, jurídico) = **risco → veto total**: não
   comprime nada desta conversa.
2. **Briefing no pedido atual** (só fatos já presentes, nunca inventados):
   ```
   [e-token piloto] tarefa=<classe>; contexto comprimido pelo Roach.
   fatos a preservar: <âncoras: números, URLs, paths, constantes, CWE...>
   responda direto ao pedido atual usando os fatos acima; se faltar
   informação, diga o que falta em vez de inventar.
   ```
3. **Economia com trava:** se depois de comprimir algo essencial sumiu
   (âncora fora, pergunta atual mutilada, sistema tocado), **reverta tudo**
   e entregue o contexto original avisando o motivo. Capacidade primeiro.

## Método (nesta ordem)

1. **Estime antes de mexer:** custo ≈ `max(caracteres/4, palavras × 1,25)`,
   somado por mensagem. Cabe no orçamento? **Não toque em nada.**
2. **Separe protegidas** (sistema, guardas, recentes) das comprimíveis.
3. **Colapse o grátis:** 3+ quebras seguidas → 2; espaços no fim de linha.
4. **Corte o miolo das antigas:** início + fim (instrução/pergunta moram nas
   pontas), marcador no meio. Fences de código inteiros, âncoras reanexadas.
5. **Some o assunto** na mensagem atual (ver garantia 7).
6. **Auto-verifique** (checklist abaixo) antes de enviar/confirmar.

## Quando NÃO comprimir (lista de veto — qualquer uma basta)

- A tarefa exige citação literal, diff exato, números conferidos ou nomes
  próprios em cada trecho — preserve verbatim ou não comprima.
- O contexto já cabe no orçamento, ou a economia estimada é < 10%
  (não vale o risco).
- Há dúvida sobre o que é “miolo descartável” — na dúvida, **não corte**.
- Mensagem de sistema/guarda no caminho, código que não cabe inteiro no
  orçamento, ou pedido atual embutido no trecho antigo.
- Alguém pediu “resumo criativo”: este método é **extrativo e determinístico**,
  nunca parafrástico. Resumo interpretativo é outro serviço, com outro nome.

## Orçamentos e limites

- Alvo padrão: entrada ≤ **50% da janela** do modelo (configurável; piso 256).
- Recentes protegidas: **2** mensagens (configurável 0–10).
- Teto de corte por mensagem/rodada: **70%** (piso de retenção).
- Se o protegido sozinho estoura o alvo: comprima só não-sistema, entregue
  acima do alvo **e avise** — teto é meta, capacidade é lei.

## Saída esperada

- As mensagens comprimidas (método manual), **ou** a confirmação com os
  números do motor (`before/after/saved_pct/compressed` do retorno `etoken`).
- Linha `[e-token] Assunto: ...` sempre que houve corte.
- Se não comprimiu: diga por quê (veto correspondente) — silêncio não é opção.

## Auto-verificação (antes de concluir)

- [ ] Sistema e guardas byte-a-byte iguais aos originais?
- [ ] Pedido atual e código íntegros (sem corte dentro de fence)?
- [ ] Âncoras (números/URLs/paths/constantes) presentes no bloco `[e-token ancoras:]`?
- [ ] Nenhuma mensagem perdeu > 70%?
- [ ] Marcador presente em todo corte; assunto presente no pedido atual?
- [ ] Economia reportada com estimativa declarada como estimativa?
- [ ] Se qualquer item falhou → **revertar para o contexto original** e dizer o motivo.

## Por que o usuário não é lesado

Porque a compressão só age no miolo antigo e repetitivo; todo o resto —
instruções, código, fatos exatos, pergunta atual — é estruturalmente
intocável, e o piso de retenção limita qualquer rodada. O que sobra é
contexto mais barato, não um modelo mais burro: a mesma instrução, o mesmo
código e os mesmos fatos, com menos repetição no caminho.
