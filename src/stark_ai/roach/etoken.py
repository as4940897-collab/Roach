"""Braco e-token do Roach: gastar menos token sem perder o assunto.

Antes de a mensagem chegar ao cerebro (servidor llama.cpp), o e-token estima
o custo em tokens e, se passar do orcamento de entrada, comprime o contexto:
colapsa repeticao, preserva blocos de codigo, mantem inicio+fim (instrucoes
costumam estar nas pontas) e anexa um resumo do assunto ao pedido mais
recente — para o modelo saber do que se trata mesmo com o miolo enxuto.

Deterministico, sem modelo extra: nao custa uma segunda inferencia para
economizar a primeira. A estimativa e grosseira de proposito (~tokens por
caracter/palavra); o ganho real e medido no servidor, nao aqui.
"""
import re
from collections import Counter

_MARKER = "\n[... e-token: trecho omitido para economizar tokens ...]\n"
_STOP = {
    "para", "com", "que", "uma", "uns", "umas", "dos", "das", "nos", "nas",
    "por", "pelo", "pela", "isso", "este", "esta", "esse", "essa", "como",
    "mais", "muito", "sobre", "entre", "sem", "seu", "sua", "meu", "minha",
    "the", "and", "for", "with", "this", "that", "from",
}
_FENCE_RE = re.compile(r"```.*?```", re.S)
_WORD_RE = re.compile(r"[A-Za-zÀ-ÿ][A-Za-zÀ-ÿ0-9_]{2,}")
# Ancora = trecho que nunca sai: numeros, URLs, caminhos, hashes, constantes.
_ANCHOR_RE = re.compile(
    r"(https?://\S+|[\w./\\-]+\.(?:py|js|ts|json|md|txt|gguf|log)|"
    r"\b\d[\d.,]*\b|\b[0-9a-f]{16,}\b|\b[A-Z][A-Z0-9_]{2,}\b|"
    r"`[^`]{2,60}`|\b(?:CWE-\d+|ERR-\d+)\b)")
# Termo de instrucao/seguranca: se a mensagem tem, ela e protegida do corte.
_GUARD_RE = re.compile(
    r"\b(?:nunca|sempre|proibido|obrigatorio|deve|nao pode|must|never|"
    r"seguranca|senha|token|credencial|chave|api[_-]?key|instrucao)\b", re.I)
MAX_CUT_PCT = 0.7  # nenhuma mensagem perde mais que 70% numa rodada

# --- Piloto de geracao (v2): o e-token conduz a resposta, nao so corta ---
_TASK_RE = re.compile(
    r"\b(calcule|resolva|converta|some|subtraia|multiplique|divida|"
    r"escreva|gere|crie|monte|traduza|explique|resuma|compare|"
    r"corrija|implemente|funcao|classe|SQL|python|javascript|c\+\+|java)\b", re.I)
_RISK_RE = re.compile(
    r"\b(cita[cç][aã]o literal|verbatim|diff|c[oó]digo-fonte|assinatura|"
    r"n[uú]mero exato|endere[cç]o|hash|certificado|jur[ií]dico|"
    r"literal|exatamente)\b", re.I)


def classify_task(text: str) -> str:
    """Classe grosseira da tarefa (sem modelo): calculo/codigo/texto/geral."""
    t = text or ""
    low = t.lower()
    if _RISK_RE.search(low):
        return "risco"
    if "```" in t or re.search(r"\b(def|class|function|return|import)\b", low):
        return "codigo"
    if re.search(r"\b(calcule|resolva|converta|some|multiplique|divida|%)\b", low):
        return "calculo"
    if _TASK_RE.search(low):
        return "geracao"
    return "geral"


def _anchors_of(text: str) -> list[str]:
    seen: list[str] = []
    for m in _ANCHOR_RE.finditer(text or ""):
        s = m.group(0)
        if s not in seen:
            seen.append(s)
    return seen


def briefing(messages: list[dict], task: str) -> str:
    """Briefing curto injetado no pedido atual: conduz o motor sem custo de modelo.

    So contem fatos ja presentes no contexto (assunto, temas, ancoras) e o
    limite de economia — nunca instrucao nova inventada. Curto o suficiente
    para caber no orcamento com a digest (o cabecalho inteiro custa pouco).
    """
    anchors = _anchors_of("\n".join(str(m.get("content", "")) for m in messages))
    lines = [f"[e-token piloto] tarefa={task}"]
    if anchors:
        lines.append("fatos: " + ", ".join(anchors[:8]))
    lines.append("responda direto; se faltar fato, diga o que falta.")
    return " | ".join(lines)


def estimate_tokens(text: str) -> int:
    """Estimativa rapida melhorada: chars + palavras + digitos (digito pesa mais).

    Continua estimativa — o numero real vem do servidor. Digitos/codigos
    tokenizam pior que prosa em pt-BR, por isso entram com peso extra.
    """
    if not text:
        return 0
    by_chars = len(text) // 4
    words = text.split()
    by_words = int(len(words) * 1.25)
    digits = sum(1 for ch in text if ch.isdigit())
    return max(1, by_chars + int(digits * 0.5), by_words)


def total_tokens(messages: list[dict]) -> int:
    return sum(estimate_tokens(str(m.get("content", ""))) for m in messages)


def subject_digest(messages: list[dict]) -> str:
    """Resumo de uma linha do assunto: 1a fala do usuario + palavras-chave."""
    first_user = next((str(m.get("content", "")) for m in messages
                       if m.get("role") == "user"), "")
    words = [w.lower() for w in _WORD_RE.findall(first_user)
             if w.lower() not in _STOP]
    top = [w for w, _ in Counter(words).most_common(4)]
    topic = " ".join(first_user.split())[:110]
    return f"Assunto: {topic}" + (f" | temas: {', '.join(top)}" if top else "")


def _anchors_span(text: str, budget_chars: int) -> str:
    """Ancora textual: numeros/URLs/paths/constantes preservados verbatim (limitado)."""
    seen: list[str] = []
    for m in _ANCHOR_RE.finditer(text):
        s = m.group(0)
        if s not in seen:
            seen.append(s)
    if not seen:
        return ""
    joined = " ".join(seen)
    cap = max(120, budget_chars // 4)
    return ("[e-token ancoras: " + joined[:cap] + "]") if len(joined) > cap else \
        ("[e-token ancoras: " + joined + "]")


def _compress_text(text: str, max_tokens: int) -> str:
    if estimate_tokens(text) <= max_tokens:
        return text
    # 1) colapsa brancos repetidos (gratis, sem perder conteudo)
    t = re.sub(r"\n{3,}", "\n\n", text)
    t = "\n".join(line.rstrip() for line in t.splitlines())
    if estimate_tokens(t) <= max_tokens:
        return t
    budget_chars = max(200, max_tokens * 4)
    # Piso de retencao (liquido do marcador): nenhuma mensagem perde >70% numa rodada.
    min_chars = int(len(t) * (1 - MAX_CUT_PCT)) + len(_MARKER)
    effective = max(budget_chars, min_chars)
    anchors = _anchors_span(t, effective)
    # 2) blocos de codigo tem prioridade: cabem inteiros se possivel
    fences = _FENCE_RE.findall(t)
    fence_chars = sum(len(f) for f in fences)
    if fences and fence_chars < effective:
        prose = _FENCE_RE.sub("", t)
        spare = max(0, effective - fence_chars - len(_MARKER) - len(anchors) - 1)
        keep = max(0, spare // 2)
        head, tail = prose[:keep], prose[len(prose) - keep:] if keep else ""
        joined = (head + _MARKER + tail).strip()
        parts = [p for p in (joined, "\n".join(fences), anchors) if p]
        return "\n".join(parts) if len(parts) > 1 else joined
    # 3) inicio + fim (instrucao/pergunta nova costuma estar no fim)
    keep = max(100, (effective - len(_MARKER) - len(anchors) - 1) // 2)
    core = (t[:keep] + _MARKER + t[len(t) - keep:]).strip()
    return (core + "\n" + anchors) if anchors else core


def compress_messages(messages: list[dict], budget_tokens: int,
                      keep_recent: int = 2, drawer_store=None) -> tuple[list[dict], dict]:
    """Comprime a conversa para caber em budget_tokens (estimativa).

    Mensagens recentes (ultimas `keep_recent`) ficam intactas sempre que o
    orcamento permite; as antigas sao comprimidas. Devolve (mensagens, stats)
    com antes/depois e a economia percentual estimada.

    Com `drawer_store` (gavetas neurais do Roach), o original de cada
    mensagem comprimida e' guardado compactado localmente e a versao curta
    ganha a referencia `gaveta:<id>` — o texto completo volta sob demanda
    (DRAWER open), em vez de se perder no corte.
    """
    msgs = [dict(m) for m in messages]
    before = total_tokens(msgs)
    last_user_text = next((str(m.get("content", "")) for m in reversed(msgs)
                           if m.get("role") == "user"), "")
    task = classify_task(last_user_text)
    stats = {"before": before, "after": before, "saved_pct": 0.0,
             "compressed": 0, "subject": "", "task": task,
             "pilot": False, "vetoed": False, "drawers": []}

    def _with_drawer(orig: str, new: str) -> str:
        if drawer_store is None or new == orig:
            return new
        try:
            meta = drawer_store.put(orig)
        except Exception:
            return new  # gaveta e' bonus: nunca quebra a compressao
        stats["drawers"].append(meta["id"])
        return new + f"\n[gaveta-neural: {meta['id']}]"
    if before <= budget_tokens or not msgs:
        return msgs, stats
    # Veto do piloto: tarefa de risco literal nao e comprimida jamais.
    if task == "risco":
        stats["vetoed"] = True
        return msgs, stats
    recent_start = max(0, len(msgs) - max(0, keep_recent))
    # Sistema, recentes e mensagens com guardas (regra/seguranca) sao protegidos.
    protected_idx = set(range(recent_start, len(msgs))) | {
        i for i, m in enumerate(msgs)
        if m.get("role") == "system"
        or _GUARD_RE.search(str(m.get("content", "")))}
    protected_tokens = sum(estimate_tokens(str(msgs[i].get("content", "")))
                           for i in protected_idx)
    old_idx = [i for i in range(len(msgs)) if i not in protected_idx]
    room_old = max(256, budget_tokens - protected_tokens)
    if old_idx:
        per = max(64, room_old // len(old_idx))
        for i in old_idx:
            content = str(msgs[i].get("content", ""))
            new = _compress_text(content, per)
            if new != content:
                new = _with_drawer(content, new)
                msgs[i] = {**msgs[i], "content": new}
                stats["compressed"] += 1
    if total_tokens(msgs) > budget_tokens:
        # nem o protegido coube: comprime so nao-sistema (orcamento total)
        per = max(64, budget_tokens // max(1, len(old_idx)))
        for i in old_idx:
            content = str(msgs[i].get("content", ""))
            new = _compress_text(content, per)
            if new != content:
                new = _with_drawer(content, new)
                msgs[i] = {**msgs[i], "content": new}
                stats["compressed"] += 1
    digest = subject_digest(msgs)
    pilot = briefing(msgs, task)
    for i in range(len(msgs) - 1, -1, -1):
        if msgs[i].get("role") == "user":
            msgs[i] = {**msgs[i],
                       "content": f"[e-token] {digest}\n{pilot}\n" +
                       str(msgs[i].get("content", ""))}
            stats["pilot"] = True
            break
    stats["after"] = total_tokens(msgs)
    stats["subject"] = digest
    if before:
        stats["saved_pct"] = round(max(0.0, 1 - stats["after"] / before) * 100, 1)
    return msgs, stats
