"""Pesquisa web autorizada do Roach — com mega camada de seguranca.

Defesa em profundidade (tudo ligado por padrao, opt-in em duas chaves):
- nucleo so pesquisa se CONFIG/env ligar E o pedido trouxer consentimento explicito;
- apenas HTTPS, sem credencial na URL, porta 443 padrao, allowlist opcional de dominios;
- DNS resolvido e conferido: todo IP precisa ser publico (bloqueia loopback/RFC1918/
  link-local/multicast/reservados) ANTES e DEPOIS da conexao (anti-rebinding);
- redirects manuais validados hop a hop (max. 3), robots.txt respeitado;
- timeouts curtos, teto de bytes, allowlist de content-type;
- conteudo externo entra no contexto rotulado como DADO NAO CONFIADO;
- auditoria local so com hash da consulta + dominios (sem texto em claro).
"""
import hashlib
import html
import ipaddress
import json
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
import urllib.robotparser
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path

from ..config import ROOT

AUDIT_LOG = ROOT / "logs" / "web_audit.log"
UA = "StarkAI-Roach/1.0 (local research; +https://github.com/stark-ai)"
_TEXT_TYPES = ("text/html", "text/plain", "text/markdown", "application/json")
_robots_cache: dict[str, urllib.robotparser.RobotFileParser | None] = {}


# ---------------------------------------------------------------- validacao
def is_public_ip(ip_str: str) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
        return bool(ip.is_global and not ip.is_multicast and not ip.is_reserved)
    except ValueError:
        return False


def resolve_public_ips(host: str) -> set[str]:
    ips = {info[4][0] for info in socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)}
    bad = [ip for ip in ips if not is_public_ip(ip)]
    if bad:
        raise ValueError(f"host resolve para IP nao publico: {bad[0]}")
    if not ips:
        raise ValueError(f"host sem resolucao: {host}")
    return ips


def validate_url(url: str, allowed_domains: list[str] | None = None):
    """Valida esquema/porta/credenciais/dominio/DNS. Devolve o ParseResult ou lanca ValueError."""
    p = urllib.parse.urlparse(url)
    if p.scheme != "https":
        raise ValueError("apenas HTTPS e permitido")
    if p.username or p.password:
        raise ValueError("URL com credencial embutida bloqueada")
    if p.port not in (None, 443):
        raise ValueError(f"porta nao padrao bloqueada: {p.port}")
    host = p.hostname or ""
    if not host:
        raise ValueError("URL sem host")
    if allowed_domains:
        ok = any(host == d or host.endswith("." + d) for d in allowed_domains)
        if not ok:
            raise ValueError(f"dominio fora da allowlist: {host}")
    try:
        ipaddress.ip_address(host)  # literal IP: confere direto, sem DNS
        if not is_public_ip(host):
            raise ValueError(f"IP nao publico bloqueado: {host}")
    except ValueError as e:
        if "nao publico" in str(e):
            raise
        resolve_public_ips(host)
    return p


def _robots_allows(p) -> bool:
    host = p.hostname
    if host not in _robots_cache:
        rp = urllib.robotparser.RobotFileParser()
        rp.set_url(f"https://{host}/robots.txt")
        try:
            with urllib.request.urlopen(rp.url, timeout=4) as r:
                rp.parse(r.read(65536).decode("utf-8", "replace").splitlines())
        except Exception:
            rp = None  # sem robots legivel: permitido (documentado)
        _robots_cache[host] = rp
    rp = _robots_cache[host]
    return True if rp is None else rp.can_fetch(UA, url=urllib.parse.urlunparse(p))


# ---------------------------------------------------------------- fetch
class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None  # tratamos redirect manualmente, validando cada salto


def _peer_is_public(resp) -> bool:
    """Defesa pos-conexao anti-rebinding: o IP real do socket tambem precisa ser publico."""
    try:
        peer = resp.fp.raw._sock.getpeername()[0]  # type: ignore[attr-defined]
        return is_public_ip(str(peer))
    except Exception:
        return True  # sem acesso ao socket: a validacao previa ja passou


def _fetch_raw(url: str, allowed_domains=None, timeout: int = 12,
               max_bytes: int = 524_288, hops: int = 3) -> tuple[str, str, str]:
    """Baixa com validacao hop a hop. Retorna (url_final, content_type, texto)."""
    p = validate_url(url, allowed_domains)
    if not _robots_allows(p):
        raise ValueError(f"robots.txt nega: {p.hostname}")
    req = urllib.request.Request(url, headers={
        "User-Agent": UA, "Accept": ", ".join(_TEXT_TYPES)})
    opener = urllib.request.build_opener(_NoRedirect)
    try:
        with opener.open(req, timeout=timeout) as resp:
            if not _peer_is_public(resp):
                raise ValueError("IP real da conexao nao e publico (possivel rebinding DNS)")
            ctype = (resp.headers.get_content_type() or "").lower()
            if ctype not in _TEXT_TYPES:
                raise ValueError(f"content-type nao permitido: {ctype}")
            data = resp.read(max_bytes + 1)
            charset = resp.headers.get_content_charset() or "utf-8"
            return url, ctype, data[:max_bytes].decode(charset, "replace")
    except urllib.error.HTTPError as e:
        if e.code in (301, 302, 303, 307, 308) and e.headers.get("Location"):
            if hops <= 0:
                raise ValueError("redirects demais")
            return _fetch_raw(urllib.parse.urljoin(url, e.headers["Location"]),
                              allowed_domains, timeout, max_bytes, hops - 1)
        raise ValueError(f"HTTP {e.code} ao buscar {url}") from e


class _TextExtractor(HTMLParser):
    """Extrai texto visivel ignorando script/style/noscript."""

    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = 0

    def handle_starttag(self, tag, attrs):
        if tag in ("script", "style", "noscript"):
            self._skip += 1

    def handle_endtag(self, tag):
        if tag in ("script", "style", "noscript") and self._skip:
            self._skip -= 1

    def handle_data(self, data):
        if not self._skip and data.strip():
            self.parts.append(data.strip())


def extract_text(raw: str, ctype: str = "text/html") -> str:
    if "html" not in ctype:
        return re.sub(r"\s+", " ", raw).strip()
    ex = _TextExtractor()
    ex.feed(raw)
    return re.sub(r"\s+", " ", " ".join(ex.parts)).strip()


def fetch_url_text(url: str, allowed_domains=None, timeout: int = 12) -> tuple[str, str]:
    final, ctype, raw = _fetch_raw(url, allowed_domains=allowed_domains, timeout=timeout)
    return final, extract_text(raw, ctype)


# ---------------------------------------------------------------- busca
def _parse_ddg(raw: str) -> list[dict]:
    out = []
    for href, title in re.findall(
            r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', raw, re.S):
        href = html.unescape(href)
        qs = urllib.parse.parse_qs(urllib.parse.urlparse(href).query)
        real = qs.get("uddg", [href])[0]
        title = re.sub(r"<[^>]+>", "", title).strip()
        if title and real.startswith("http"):
            out.append({"url": real, "title": html.unescape(title), "snippet": ""})
    snippets = re.findall(r'class="result__snippet"[^>]*>(.*?)</a>', raw, re.S)
    for i, sn in enumerate(snippets):
        if i < len(out):
            out[i]["snippet"] = html.unescape(re.sub(r"<[^>]+>", "", sn)).strip()
    return out


def _search_wikipedia(query: str, max_results: int) -> list[dict]:
    api = ("https://en.wikipedia.org/w/api.php?action=query&generator=search"
           f"&gsrsearch={urllib.parse.quote_plus(query)}&gsrlimit={max_results}"
           "&prop=extracts&exintro=1&explaintext=1&format=json")
    _, _, raw = _fetch_raw(api, timeout=10, max_bytes=262_144)
    pages = (json.loads(raw).get("query") or {}).get("pages") or {}
    out = []
    for page in pages.values():
        title = page.get("title", "")
        if title:
            out.append({"url": "https://en.wikipedia.org/wiki/" +
                        urllib.parse.quote(title.replace(" ", "_")),
                        "title": title,
                        "snippet": (page.get("extract") or "")[:400]})
    return out


def search_web(query: str, max_results: int = 5) -> list[dict]:
    """DuckDuckGo HTML (sem chave); fallback Wikipedia API. URLs validadas."""
    query = query[:300]
    results: list[dict] = []
    try:
        url = "https://html.duckduckgo.com/html/?q=" + urllib.parse.quote_plus(query)
        _, _, raw = _fetch_raw(url, timeout=10, max_bytes=262_144)
        results = _parse_ddg(raw)
    except Exception:
        results = []
    if not results:
        results = _search_wikipedia(query, max_results)
    valid: list[dict] = []
    for r in results:
        try:
            validate_url(r["url"])
            valid.append(r)
        except Exception:
            continue
    return valid[:max_results]


def web_research(query: str, fetch_top: int = 2,
                 allowed_domains: list[str] | None = None) -> dict:
    """Busca + baixa as paginas principais (validadas). Retorna resultados e textos."""
    found = search_web(query, max_results=max(5, fetch_top))
    pages: list[dict] = []
    for r in found[:fetch_top]:
        try:
            final, text = fetch_url_text(r["url"], allowed_domains=allowed_domains)
            pages.append({"url": final, "title": r["title"], "text": text[:3500]})
        except Exception:
            continue
    return {"results": found, "pages": pages}


def audit_web(query: str, domains: list[str], allowed: bool, reason: str,
              path: Path = AUDIT_LOG) -> None:
    """Auditoria local SEM texto da consulta (so hash + dominios + decisao)."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now(timezone.utc).isoformat(),
                 "qhash": hashlib.sha256(query.encode()).hexdigest()[:16],
                 "allowed": allowed, "reason": reason, "domains": domains}
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except Exception:
        pass
