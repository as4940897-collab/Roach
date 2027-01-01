---
name: video-cinematografico
description: Cinematic video production for AI-generated video. Direct high-production videos end to end — brief, visual bible, script, shot list, per-shot English prompts with negative prompts and seeds, continuity (character/wardrobe/props/light), editing rhythm, sound/voice/subs in pt-BR, color and delivery QC. Use whenever creating, scripting, prompting or reviewing any video (ads, product films, brand pieces, social cuts, Stark institutional videos) or asked for "cinematic", "film-like" or "high production" video. Higher standard by default: no burned-in fake text, no morphing subjects, no unlicensed assets.
metadata:
  opencode/autoinvoke: true
---

# Vídeo Cinematográfico — direção de vídeo gerado por IA

Skill de **produção cinematográfica** da STARK TECHNOLOGISE: transformar um
briefing seco em um filme curto de padrão alto — roteiro, shot list,
prompts por plano, continuidade, montagem, som e QC de entrega. Vale
para qualquer gerador (Veo, Runway, Kling, Luma, Pika, Sora etc.) e
editor (DaVinci, Premiere, CapCut): a direção é da skill, a ferramenta é plug-in.

Princípio: **cinema é intenção por plano.** Vídeo bonito “no prompt” sem
roteiro, sem continuidade e sem QC é só clipe. Padrão alto = cada plano
existe por um motivo, o conjunto tem ritmo, luz e som coerentes, e o
arquivo final passa no checklist antes de sair.

## 1. Fluxo obrigatório (nesta ordem)

1. **Brief** — colete (pergunte o que faltar; não invente):
   objetivo (vender/ensinar/emocionar?), duração alvo, formato
   (16:9 YouTube/TV, 9:16 Reels/TikTok, 1:1 feed, 4:5), público, tom
   (épico/íntimo/técnico/institucional), referências visuais, ferramenta
   disponível, prazo/orçamento e direitos (música, rostos, marcas).
2. **Bíblia visual** — feche ANTES de gerar o primeiro plano (seção 2).
3. **Roteiro** — estrutura em 3 atos ou arco de anúncio (gancho → prova
   → CTA), com narração/legendas escritas em pt-BR já nesta fase.
4. **Shot list** — tabela de planos (seção 3), com duração estimada de
   cada um somando a duração alvo (±10%).
5. **Gerar por plano** — 1 prompt por plano (seção 4), sempre com
   negative prompt, seed/referência de continuidade e sobra de captação
   (gere ~20–30% a mais; corte é na montagem).
6. **Montar** — edição, cor, som, voz/legendas (seção 5). Texto em tela
   entra **na edição**, nunca queimado pelo gerador.
7. **QC + entregar** — checklist da seção 6 e relatório final (seção 7).
   Sem QC aprovado, não entrega: corrige ou regenera o plano ruim.

## 2. Bíblia visual (fechar antes de gerar)

Escreva um bloco curto e reuse-o **verbatim** nos prompts:

```text
ESTILO: fotografia cinematográfica, [épico/íntimo/documental],
paleta [cores dominantes], luz [prática/dourada/contraluz], textura de
filme 35mm, grão sutil, profundidade de campo rasa, contraste suave,
preto não esmagado. Lente [anamórfica 40mm / tele 85mm]. Movimento de
câmera contido e intencional; nada de tremida gratuita.
PERSONAGEM/PRODUTO: [descrição fixa: rosto, cabelo, roupa, acessório]
— idêntico em todos os planos.
LUZ-CHAVE: [direção e temperatura dominantes].
PROIBIDO: texto na tela, logotipos inventados, rostos de terceiros
reais, marcas não autorizadas, deformidades (mãos/dedos extras,
morphing), estética de banco de imagem genérico.
```

**Preset Stark (vídeos da casa):** fundo preto profundo (`#0a0a0c`),
prata/branco metálico, luz dura lateral com rim prateado, névoa fina,
movimentos lentos de câmera (dolly-in, orbit suave), minimalismo —
produto/emblema como herói, texto só na edição. Narração pt-BR sóbria,
sem clichê de “revolução”.

## 3. Shot list (modelo)

| # | Plano | Câmera | Ação (1 verbo) | Duração | Áudio |
|---|---|---|---|---|---|
| 1 | Extreme wide | estático/grua sobe | revelar o lugar | 4s | ambiente + fade-in |
| 2 | Close-up detalhe | dolly-in lento | a mão toca o objeto | 3s | detalhe sonoro |
| 3 | Médio | tracking lateral | o personagem atravessa | 5s | passos/música |
| 4 | Rosto 3/4 | leve handheld | ele decide (olhar) | 3s | respiração |
| 5 | Herói final | orbit 30° | o produto no centro | 4s | pico musical + CTA |

Regras: um **verbo** por plano; plano sem ação não entra. Varie a escala
para ritmo (longo→detalhe→humano→herói). Respeite a **regra dos 180°**
e a direção de olhar/movimento entre planos contíguos.

## 4. Prompt por plano (formato obrigatório)

Geradores respondem melhor em inglês: prompt de geração em **EN**;
narração, legendas e texto em tela em **pt-BR** (na edição). Frase
curta, substantivos concretos, câmera primeiro:

```text
SHOT 01 — [nome]: {duração}s, {aspect}, {fps/motion}
PROMPT (EN): [camera movement + shot size], [subject + ONE action],
[setting/weather], [lighting from the bible], [lens/DOF], [mood],
photorealistic, cinematic color grade, film grain. [continuity clause:
same character/product as reference, same wardrobe]
NEGATIVE: text, watermark, logo, deformed hands, extra fingers,
morphing face, flicker, cartoonish, oversaturated, shaky cam
PARAMS: aspect_ratio=16:9, seed=<fixar e reusar>, reference=image/character sheet,
first_frame/last_frame=<quando o corte exigir>
EDIT: entra em [transição: corte seco/J-cut/L-cut/crossfade], áudio [ ]
```

Vocabulário que funciona (troque o genérico por isto):

- **Planos:** extreme wide shot, wide shot, medium shot, close-up,
  extreme close-up, over-the-shoulder, top-down.
- **Câmera:** slow dolly-in, lateral tracking shot, crane up,
  gimbal orbit, slow push-in, static locked-off (planos “respirando”
  pedem estáticos — nem tudo precisa se mover).
- **Luz:** golden hour backlight, soft window light, hard side light
  with silver rim light, practical lights, volumetric light through haze.
- **Tempo:** shoot at 48/60 fps for slow motion; peça “slow motion
  50%” no plano, não no arquivo todo. 24 fps é o padrão cinema quando
  a ferramenta permite escolher.

Continuidade (o que separa amador de profissional): fixe **seed +
imagem de referência** do personagem/produto; descreva roupa/prop
iguais em todo prompt; luz-chave sempre da mesma direção; na dúvida,
gere o plano vizinho reaproveitando o **último frame** do anterior
(image-to-video) em vez de recomeçar do zero. Mãos e rostos em close
são os planos que mais quebram: encurte, simplifique a ação, prefira
3/4 ou detalhe parcial — e revise frame a frame no QC.

## 5. Montagem, cor e som

- **Ritmo:** corte na ação (não depois dela); respire 12–24 frames nos
  planos-herói. J-cut/L-cut para costurar som entre planos. Sem
  transições decorativas gratuitas (whip/zoom só se forem a linguagem
  do vídeo inteiro).
- **Cor:** um LUT/grade único para o filme; proteja pele e pretos
  (nada de preto esmagado salvo preset Stark, e mesmo lá com detalhe).
- **Som:** camadas — ambiente, efeitos pontuais, música licenciada
  (nada de trilha com direitos duvidosos), voz por último na mix.
  Voz pt-BR: frase curta, respiração natural, sem “voz de locutor de
  rádio” se o tom for íntimo. Alvo de entrega streaming: ~−14 LUFS
  integrados, pico ≤ −1 dBTP; nunca deixe a música brigar com a fala.
- **Texto/legendas:** título e CTA na edição, fonte da bíblia; legenda
  fechada (.srt) + queimada quando o destino for mudo-primeiro
  (Reels/Stories). Revise ortografia pt-BR em voz alta.

## 6. QC cinematográfico (gate antes de entregar)

Reprove e regenere o plano se qualquer item falhar:

- [ ] Sem morphing: rosto/mãos/produto estáveis quadro a quadro.
- [ ] Continuidade: mesmo personagem, roupa, prop, direção de luz e
      de olhar entre planos vizinhos.
- [ ] Sem texto/logotipo inventado queimado pelo gerador.
- [ ] Exposição e cor coerentes (sem estouro de branco nem preto
      esmagado sem detalhe); grão consistente.
- [ ] Movimento intencional (nada de flutuação/tremida sem motivo).
- [ ] Áudio: fala inteligível, sincronia, loudness no alvo, sem clip.
- [ ] Legendas corretas em pt-BR; créditos/licenças em arquivo.
- [ ] Direitos: música, vozes, rostos e marcas autorizados e registrados.

## 7. Entregáveis e relatório final obrigatório

Entregue: master no formato do destino (ex.: 4K/1080p H.264 ou ProRes
conforme o uso), corte vertical/tablet se o brief pedir, .srt,
thumbnail (frame real do filme — nunca frame com defeito), e o pacote
de produção (roteiro + shot list + prompts/seeds) arquivado.

```text
Video cinematografico — <titulo> (<duracao>, <aspect>)
brief: objetivo/publico/tom em 1 linha
biblia: paleta/luz/lente/personagem em 1 linha
planos: <n> gerados, <n> aprovados, <n> regenerados (motivo principal)
montagem: ritmo/cor/grade; audio: vozes + loudness medido
qc: [aprovado | pendencias itemizadas]
direitos: musica/vozes/imagens — licencas registradas em <arquivo>
arquivos: master=<path> | legendas=<path> | pacote=<path>
```

## 8. Limites conhecidos (honestidade da skill)

- Gerador nenhum garante consistência perfeita em close longo de
  rosto/mãos: a skill reduz o defeito (seed, referência, planos curtos),
  o QC é quem aprova. Não afirme “perfeito” — afirme o que foi revisado.
- Ferramentas mudam de nome, preço e política com frequência: confirme
  limites/licenças **na ferramenta do dia**; nada aqui promete recurso
  específico de um produto.
- Nunca gere vídeo de pessoa real sem consentimento documentado, nem
  imite personagem/marca de terceiros. Deepfake “engraçado” continua
  sendo deepfake.
- Vídeo gerado é pré-visualização até a montagem: corte, cor e som são
  50% do padrão percebido. Planeje tempo para a pós, não só para gerar.
