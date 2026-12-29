"""Roteador heuristico e deterministico (zero custo, zero carga de modelo).

Economico por design: decide SEM carregar LLM. O classificador por modelo
(1.5B) entra depois, medido contra esta baseline.

Regras: sinais de codigo -> coder-7b | tarefa longa/complexa -> general-4b
| resto (curto/simples) -> fast-1.5b.
"""
import re
from dataclasses import dataclass

from .models import CODER_7B, FAST_1_5B, GENERAL_4B

CODE_WORDS = (
    "codigo", "código", "função", "funcao", "script", "programa", "bug", "debug",
    "refator", "compil", "python", "javascript", "typescript", "java ", "sql",
    "regex", "expressao regular", "expressão regular", "api rest", "endpoint", "classe", "método", "metodo", "variável",
    "variavel", "loop", "array", "git ", "docker", "query", "algoritmo",
    "code", "function", "refactor", "implement", "stack trace",
    "sintaxe", "depur", "nullpointer",
)

# Token de linguagem/ferramenta e' sinal forte isolado: prompts reais de codigo
# frequentemente tem UM sinal so ("funcao recursiva em Rust", "script bash").
# Trade-off aceito: "compare Python e Java" vai p/ coder-7b (responde bem,
# gasta mais) — erro de custo, nao de capacidade. Inverso (codigo->1.5B) e' pior.
LANG_TOKENS = {"python", "javascript", "typescript", "java", "rust", "bash",
               "golang", "kotlin", "swift", "php", "ruby", "perl", "scala",
               "sql", "regex", "cpp", "csharp"}
# "C++"/"C#" somem na tokenizacao por letras: sinal forte detectado a parte.
LANG_SYMBOLS = re.compile(r"(?:\bc\+\+|\bc#)(?![a-z0-9])", re.I)
CODE_EXT = re.compile(r"\.[a-z]{1,4}\b", re.I)
FENCE = "```"
# Pedido de seguranca (defensivo ou conceitual) vai para o coder-7b: e o modelo
# que cobre auditoria/correcao com CWE ate um CyberCoder vencer a avaliacao.
SECURITY_WORDS = (
    "sql injection", "sqli", "xss", "csrf", "ssrf", "xxe", "redos", "path traversal",
    "buffer overflow", "estouro de buffer", "command injection", "injecao de comando",
    "injeção de comando", "injeção de sql", "injecao de sql", "vulnerabil",
    "vulnerability", "cwe-", "owasp", "exploit", "malware", "ransomware",
    "keylogger", "phishing", "sanitiz", "parametriz", "parametr", "prepared statement",
    "allowlist", "desserializa", "pickle.loads", "strcpy", "memcpy", "use-after-free",
    "race condition", "condicao de corrida", "condição de corrida", "overflow",
    "underflow", "out-of-bounds", "fora dos limites", "log injection", "xpath injection",
    "ldap injection", "open redirect", "timing attack", "senha", "senhas", "bcrypt",
    "criptograf", "jwt", "hardcoded", "chave de api", "api key", "segredo de",
    "autentica", "autoriza", "permissao", "permissão", "privilégio", "privilegio",
    "seguranca", "segurança", "defensiv", "vazamento de dados", "texto claro",
    "hash de senha", "hash da senha", "tokens de sessao", "tokens de sessão",
    "aleatoriedade", "insegura", "inseguro", "access-control", "cors",
    "validar json", "validacao de entrada", "validação de entrada", "quebras de linha",
    "os.path.join", "input validation",
)
COMPLEX_WORDS = (
    "explique", "detalhad", "analise", "análise", "compare", "comparar",
    "passo a passo", "projet", "arquitetura", "vantagens e desvantagens",
    "resuma", "traduza", "prove", "calcule", "estrategia",
    "estratégia", "pesquis", "explain", "analyze", "compare", "design a",
    "poema", "conto", "redija", "descreva", "escreva um texto", "escreva uma carta",
    "diferenc",
)


@dataclass(frozen=True)
class Decision:
    model_id: str
    reason: str
    draft_id: str | None = None     # speculative decoding sugerido


def route(prompt: str) -> Decision:
    p = prompt.lower()
    has_fence = FENCE in prompt
    code_hits = sum(w in p for w in CODE_WORDS)
    ext_hits = len(re.findall(r"\.(py|js|ts|tsx|jsx|java|c|cpp|go|rs|rb|php|sh|sql|json)\b", p))

    tokens = set(re.findall(r"[a-zà-ÿ0-9]+", p))
    lang_hit = tokens & LANG_TOKENS
    if LANG_SYMBOLS.search(p):
        lang_hit = lang_hit | {"c++"}
    strong_phrase = "expressao regular" in p or "expressão regular" in p
    security_hit = any(w in p for w in SECURITY_WORDS)
    # Nota: nenhum CyberCoder venceu os gates ate aqui (v1 3/12 ao vivo vs coder-7b;
    # v6/v7/v8 mistos nas evals normalizadas de 2026-12-22). Rota de codigo (incl.
    # seguranca) segue no coder-7b ate um CyberCoder vence-los; CyberCoder-1 e' manual.
    if security_hit:
        return Decision(CODER_7B.id, "pedido de seguranca -> coder-7b (rota atual)",
                        draft_id="fast-1.5b")
    if has_fence or ext_hits >= 1 or code_hits >= 2 or lang_hit or strong_phrase:
        why = "bloco de codigo" if has_fence else (
            f"linguagem detectada ({sorted(lang_hit)[0]})" if lang_hit
            else f"sinais de codigo ({code_hits} termos)")
        return Decision(CODER_7B.id, why, draft_id="fast-1.5b")

    complex_hits = sum(w in p for w in COMPLEX_WORDS)
    if complex_hits >= 1 or len(prompt) > 400:
        return Decision(GENERAL_4B.id, "tarefa longa/analitica -> general-4b")

    return Decision(FAST_1_5B.id, "tarefa curta -> fast-1.5b (economico)")
