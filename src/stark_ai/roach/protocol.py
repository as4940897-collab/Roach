"""Linguagem Roach (roach/1): envelope unico de mensagens cerebro <-> maquina.

Formato wire: JSON compacto, 1 mensagem por linha (JSONL) ou chamada direta.
{"v":1,"id":7,"type":"INFER","payload":{...}}
Tipos: HELLO, INFER, EMBED, STATUS, SHUTDOWN (pedidos) |
       RESPONSE (resposta ao pedido, mesmo id) | TOKEN (streaming, mesmo id)
"""
import json

VERSION = 1
HELLO, INFER, EMBED, STATUS, SHUTDOWN, CONFIG, WARM, WEB_SEARCH, DIAGNOSE, GUARDIAN, TRAIN, SENTINEL, DRAWER = (
    "HELLO", "INFER", "EMBED", "STATUS", "SHUTDOWN", "CONFIG", "WARM", "WEB_SEARCH", "DIAGNOSE", "GUARDIAN", "TRAIN", "SENTINEL", "DRAWER")
RESPONSE, TOKEN, NOTIFY = "RESPONSE", "TOKEN", "NOTIFY"


def make_msg(type_: str, id_: int, payload: dict | None = None) -> dict:
    return {"v": VERSION, "id": id_, "type": type_, "payload": payload or {}}


def encode(msg: dict) -> str:
    """Serializacao compacta (sem espacos): menos bytes na pipe/memoria."""
    return json.dumps(msg, ensure_ascii=False, separators=(",", ":"))


def decode(line: str) -> dict:
    msg = json.loads(line)
    if msg.get("v") != VERSION:
        raise ValueError(f"versao Roach nao suportada: {msg.get('v')!r} (esperado {VERSION})")
    for key in ("id", "type"):
        if key not in msg:
            raise ValueError(f"mensagem Roach sem '{key}': {line[:120]}")
    msg.setdefault("payload", {})
    return msg
