import ipaddress
import socket
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

try:
    from ddgs import DDGS
except ImportError:
    DDGS = None

from config import get_settings
from schemas import ToolResult


_FORBIDDEN_NETS = [
    ipaddress.ip_network(n)
    for n in (
        "0.0.0.0/8", "10.0.0.0/8", "100.64.0.0/10", "127.0.0.0/8",
        "169.254.0.0/16", "172.16.0.0/12", "192.0.0.0/24", "192.0.2.0/24",
        "192.168.0.0/16", "198.18.0.0/15", "198.51.100.0/24", "203.0.113.0/24",
        "224.0.0.0/4", "240.0.0.0/4", "::/128", "::1/128", "fc00::/7",
        "fe80::/10", "ff00::/8",
    )
]


def _is_forbidden_ip(ip: ipaddress._BaseAddress) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return (
        any(ip in net for net in _FORBIDDEN_NETS)
        or ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_reserved
        or ip.is_multicast
        or ip.is_unspecified
    )


def _validate_url(
    url: str,
    settings,
    resolver: Optional[Callable] = None,
) -> Tuple[bool, Optional[ToolResult]]:
    if not isinstance(url, str) or not url.strip():
        return False, ToolResult.failure("blocked_url", "URL tidak boleh kosong.")
    try:
        parsed = urlsplit(url.strip())
    except ValueError as exc:
        return False, ToolResult.failure("blocked_url", f"URL tidak valid: {exc}")
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        return False, ToolResult.failure("blocked_url", "Hanya skema http/https yang diizinkan.")
    if parsed.username or parsed.password:
        return False, ToolResult.failure("blocked_url", "URL dengan kredensial userinfo ditolak.")
    host = parsed.hostname
    if not host:
        return False, ToolResult.failure("blocked_url", "Hostname tidak ada di URL.")
    try:
        port = parsed.port or (443 if scheme == "https" else 80)
    except ValueError:
        return False, ToolResult.failure("blocked_url", "Port URL tidak valid.")
    if port not in settings.web_allowed_ports:
        return False, ToolResult.failure("blocked_url", f"Port {port} tidak diizinkan.")

    try:
        ip_obj = ipaddress.ip_address(host)
    except ValueError:
        ip_obj = None
    if ip_obj is not None:
        if not settings.web_allow_ip_literal:
            return False, ToolResult.failure("ssrf_blocked", "URL berupa IP literal ditolak oleh kebijakan.")
        if _is_forbidden_ip(ip_obj):
            return False, ToolResult.failure("ssrf_blocked", f"IP {host} berada di jaringan terlarang.")

    resolve_func = resolver or socket.getaddrinfo
    try:
        infos = resolve_func(host, port, type=socket.SOCK_STREAM)
    except Exception as exc:
        return False, ToolResult.failure("network_error", f"Gagal resolve DNS '{host}': {exc}", retryable=True)
    if not infos:
        return False, ToolResult.failure("network_error", f"DNS tidak mengembalikan alamat untuk '{host}'.", retryable=True)
    for info in infos:
        sockaddr = info[4]
        addr = sockaddr[0]
        try:
            resolved_ip = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_forbidden_ip(resolved_ip):
            return False, ToolResult.failure("ssrf_blocked", f"Host '{host}' resolve ke IP terlarang {addr}.")
    return True, None


def _extract_readable_text(html: str, max_chars: int) -> Tuple[str, str, bool]:
    soup = BeautifulSoup(html, "html.parser")
    title = soup.title.get_text(" ", strip=True) if soup.title else ""
    for tag in soup(["script", "style", "noscript", "nav", "footer", "header", "aside", "form", "svg"]):
        tag.decompose()

    root = None
    for selector in ("article", "main", "[role='main']", ".content", "#content"):
        node = soup.select_one(selector)
        if node and len(node.get_text(" ", strip=True)) > 80:
            root = node
            break
    if root is None:
        root = soup.body or soup

    parts: List[str] = []
    for node in root.find_all(["h1", "h2", "h3", "p", "li", "tr"]):
        if node.name == "tr":
            cells = [c.get_text(" ", strip=True) for c in node.find_all(["th", "td"])]
            text = " | ".join(c for c in cells if c)
        else:
            text = node.get_text(" ", strip=True)
        if text:
            parts.append(text)

    joined = "\n".join(parts).strip()
    if not joined:
        joined = root.get_text("\n", strip=True)
    truncated = len(joined) > max_chars
    return title, joined[:max_chars], truncated


def web_fetch(url: str) -> ToolResult:
    settings = get_settings()
    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 LocalAIAgent"}
    current_url = url
    redirects = 0
    response = None
    try:
        while True:
            ok, err = _validate_url(current_url, settings)
            if not ok:
                return err
            try:
                response = session.get(
                    current_url,
                    headers=headers,
                    timeout=(settings.web_connect_timeout, settings.web_read_timeout),
                    verify=True,
                    stream=True,
                    allow_redirects=False,
                )
            except requests.exceptions.SSLError as exc:
                return ToolResult.failure("tls_error", f"Verifikasi TLS gagal: {exc}")
            except requests.exceptions.Timeout as exc:
                return ToolResult.failure("timeout", f"Request timeout: {exc}", retryable=True)
            except requests.exceptions.RequestException as exc:
                return ToolResult.failure("network_error", f"Gagal koneksi: {exc}", retryable=True)

            if response.status_code in (301, 302, 303, 307, 308):
                location = response.headers.get("Location")
                response.close()
                if not location:
                    return ToolResult.failure("http_error", "Redirect tanpa Location header.", metadata={"status": response.status_code})
                if redirects >= settings.web_max_redirects:
                    return ToolResult.failure("too_many_redirects", "Melebihi batas redirect.", metadata={"redirects": redirects})
                current_url = urljoin(current_url, location)
                redirects += 1
                continue
            break

        final_url = response.url or current_url
        status = response.status_code
        if status >= 400:
            return ToolResult.failure("http_error", f"HTTP {status}", metadata={"status": status, "url": final_url})
        content_type = (response.headers.get("Content-Type") or "").split(";")[0].strip().lower()
        allowed_types = {"text/html", "application/xhtml+xml", "text/plain"}
        if content_type not in allowed_types:
            return ToolResult.failure(
                "unsupported_content",
                f"Content-Type '{content_type or 'unknown'}' tidak didukung.",
                metadata={"content_type": content_type, "url": final_url},
            )
        content_length = response.headers.get("Content-Length")
        if content_length and content_length.isdigit() and int(content_length) > settings.web_max_bytes:
            return ToolResult.failure(
                "too_large",
                f"Content-Length {content_length} melebihi batas {settings.web_max_bytes} byte.",
                metadata={"content_length": int(content_length)},
            )
        chunks = []
        total = 0
        for chunk in response.iter_content(chunk_size=8192):
            if not chunk:
                continue
            total += len(chunk)
            if total > settings.web_max_bytes:
                return ToolResult.failure(
                    "too_large",
                    f"Respons melebihi batas {settings.web_max_bytes} byte.",
                    metadata={"bytes_read": total},
                )
            chunks.append(chunk)
        raw_bytes = b"".join(chunks)
        encoding = response.encoding or "utf-8"
        try:
            body_text = raw_bytes.decode(encoding, errors="replace")
        except LookupError:
            body_text = raw_bytes.decode("utf-8", errors="replace")

        if content_type == "text/plain":
            title = final_url
            text = body_text.strip()
            truncated = len(text) > settings.web_max_chars
            text = text[: settings.web_max_chars]
        else:
            title, text, truncated = _extract_readable_text(body_text, settings.web_max_chars)
            if not text.strip():
                return ToolResult.failure("extraction_failed", "Tidak ada teks yang bisa diekstrak dari halaman.", metadata={"url": final_url})
            lower = text.lower()
            if len(text) < 120 and any(m in lower for m in ("javascript is disabled", "enable javascript", "client challenge", "verify you are human")):
                return ToolResult.failure(
                    "extraction_failed",
                    "Halaman tampaknya memerlukan JavaScript/anti-bot; teks tidak bisa diekstrak.",
                    metadata={"url": final_url, "reason": "anti_bot"},
                )

        data = {
            "url": url,
            "final_url": final_url,
            "status": status,
            "title": title,
            "content_type": content_type,
            "retrieved_at": datetime.now(timezone.utc).isoformat(),
            "text": text,
            "char_count": len(text),
            "truncated": truncated,
            "redirects": redirects,
        }
        return ToolResult.success(data, metadata={k: v for k, v in data.items() if k != "text"})
    except Exception as exc:
        return ToolResult.failure("internal_error", f"Gagal fetch: {exc}")
    finally:
        if response is not None:
            try:
                response.close()
            except Exception:
                pass
        session.close()


def web_search(query: str, max_results: Optional[int] = None) -> ToolResult:
    settings = get_settings()
    if not isinstance(query, str) or not query.strip():
        return ToolResult.failure("invalid_arguments", "query tidak boleh kosong.")
    query = query.strip()[:200]
    try:
        limit = int(max_results) if max_results is not None else settings.search_max_results
    except (TypeError, ValueError):
        return ToolResult.failure("invalid_arguments", "max_results harus integer.")
    if limit < 1 or limit > 10:
        return ToolResult.failure("invalid_arguments", "max_results harus di rentang 1..10.")
    limit = min(limit, settings.search_max_results)
    try:
        from ddgs import DDGS as _DDGS
    except ImportError:
        _DDGS = None
    if DDGS is not None:
        _DDGS = DDGS
    if _DDGS is None:
        return ToolResult.failure("internal_error", "Library ddgs tidak terpasang.")
    try:
        raw_results = _DDGS().text(query, max_results=limit) or []
    except Exception as exc:
        return ToolResult.failure("network_error", f"Gagal terhubung ke mesin pencari: {exc}", retryable=True)

    results = []
    for item in raw_results:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        href = str(item.get("href") or "").strip()
        body = str(item.get("body") or "").strip()[:300]
        if not href:
            continue
        results.append({"title": title, "url": href, "snippet": body})
    if not results:
        return ToolResult.failure("empty_results", f"Hasil pencarian kosong untuk '{query}'.", retryable=False)
    return ToolResult.success(
        {"query": query, "results": results},
        metadata={"query": query, "result_count": len(results), "snippets_only": True},
    )