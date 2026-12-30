from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

from verification import verify_numbers

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")
_DOI_RE = re.compile(r"10\.\d{4,9}/[^\s\[\]<>\"']+", re.I)
_PAGE_RE = re.compile(r"(?:hlm\.?|halaman|page|p\.)\s*(\d+)", re.I)
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_BRACKET_RE = re.compile(r"\[([^\[\]\n]{3,400})\]")
_SENTENCE_SPLIT_RE = re.compile(r"[.!?]\s+")
_ABBREV = {
    "hlm", "hal", "halaman", "p", "pp", "page", "no", "vol", "ed", "eds", "dkk", "al",
    "dr", "prof", "ir", "ybs", "spp", "gb", "gbr", "fig", "tab", "eq", "vs", "dsb",
    "tsb", "sek", "rp", "jl", "persen", "approx", "ca", "cf", "dll",
}

_STOPWORDS = {
    "yang", "dan", "di", "ke", "dari", "untuk", "pada", "dengan", "dalam", "adalah", "atau",
    "ini", "itu", "sebagai", "oleh", "akan", "dapat", "tidak", "juga", "serta", "karena",
    "bahwa", "telah", "sudah", "lebih", "dari", "para", "suatu", "sebuah", "secara", "sangat",
    "the", "and", "of", "to", "in", "on", "for", "with", "is", "are", "was", "were", "that",
    "this", "these", "those", "by", "as", "at", "or", "an", "a", "be", "been", "from", "it",
}

STATUS_LABELS = {
    "didukung": "Didukung bukti",
    "sebagian": "Didukung sebagian",
    "perlu_ditinjau": "Perlu ditinjau",
    "tidak_didukung": "Tidak didukung",
    "belum_cukup_bukti": "Belum cukup bukti",
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _normalize_doi(value: Any) -> str:
    raw = str(value or "").strip()
    raw = re.sub(r"^(https?://(dx\.)?doi\.org/|doi:\s*)", "", raw, flags=re.I)
    return raw.strip().rstrip(".,;)]}>\"'").lower()


def _tokens(text: str) -> set[str]:
    out = set()
    for token in _TOKEN_RE.findall((text or "").lower()):
        if len(token) < 3 or token in _STOPWORDS or token.isdigit():
            continue
        out.add(token)
    return out


def _overlap(claim_text: str, source_text: str) -> float:
    ct = _tokens(claim_text)
    if not ct:
        return 0.0
    st = _tokens(source_text)
    if not st:
        return 0.0
    return round(len(ct & st) / len(ct), 4)


def _clean_markdown(line: str) -> str:
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", line or "")
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[*_`~]+", "", text)
    text = re.sub(r"^\s*(?:[-*+•]|\d+[.)])\s+", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _split_sentences(text: str) -> List[str]:
    parts: List[str] = []
    start = 0
    for match in _SENTENCE_SPLIT_RE.finditer(text):
        end = match.start() + 1
        segment = text[start:end].strip()
        last_word = re.search(r"([A-Za-z]+)\.$", segment)
        if last_word and last_word.group(1).lower() in _ABBREV:
            continue
        if segment:
            parts.append(segment)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def split_claims(text: str) -> List[Dict[str, str]]:
    claims: List[Dict[str, str]] = []
    in_code = False
    section = ""
    for raw_line in (text or "").splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code:
            continue
        if not stripped:
            continue
        heading = re.match(r"^(#{1,6})\s+(.+?)\s*$", stripped)
        if heading:
            section = heading.group(2).strip()
            continue
        if stripped.startswith("|"):
            continue
        cleaned = _clean_markdown(stripped)
        if len(cleaned) < 12:
            continue
        for part in _split_sentences(cleaned):
            part = part.strip()
            if len(part) >= 12:
                claims.append({"text": part, "section": section})
    return claims


def extract_citations(text: str) -> List[Dict[str, Any]]:
    refs: List[Dict[str, Any]] = []
    for match in _BRACKET_RE.finditer(text or ""):
        raw = match.group(1).strip()
        if not raw or raw.startswith("^") or re.fullmatch(r"[\d,\s-]+", raw):
            continue
        if raw.lower().startswith(("http://", "https://", "www.")):
            continue
        page_m = _PAGE_RE.search(raw)
        year_m = _YEAR_RE.search(raw)
        doi_m = _DOI_RE.search(raw)
        refs.append({
            "raw": raw,
            "page": int(page_m.group(1)) if page_m else None,
            "year": year_m.group(0) if year_m else "",
            "doi": _normalize_doi(doi_m.group(0)) if doi_m else "",
        })
    return refs


def _match_doc(ref: Dict[str, Any], docs: List[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    raw_norm = _norm(ref.get("raw") or "")
    raw_low = raw_norm
    if ref.get("doi"):
        for doc in docs:
            if _normalize_doi(doc.get("doi")) == ref["doi"]:
                return doc
    best = None
    best_score = 0.0
    for doc in docs:
        title = _norm(str(doc.get("title") or ""))
        if not title:
            continue
        if title in raw_low:
            return doc
        title_tokens = _tokens(title)
        if not title_tokens:
            continue
        overlap = len(title_tokens & _tokens(raw_low)) / len(title_tokens)
        year = str(doc.get("year") or "")
        if ref.get("year") and year and ref["year"] != year:
            continue
        if overlap > best_score:
            best_score = overlap
            best = doc
    if best is not None and best_score >= 0.7:
        return best
    return None


def _chunk_list(chunks_by_doc: Dict[str, List[Dict[str, Any]]], doc_id: str, page: Optional[int]) -> List[Dict[str, Any]]:
    chunks = chunks_by_doc.get(doc_id, [])
    if page is None:
        return chunks
    same_page = [c for c in chunks if int(c.get("page") or 0) == int(page)]
    return same_page or chunks


def _check_citation(ref: Dict[str, Any], claim_text: str, docs: List[Dict[str, Any]],
                    chunks_by_doc: Dict[str, List[Dict[str, Any]]]) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    doc = _match_doc(ref, docs)
    check: Dict[str, Any] = {
        "raw": ref.get("raw", ""),
        "page": ref.get("page"),
        "doc_id": None,
        "title": "",
        "status": "tidak_ditemukan",
        "match_score": 0.0,
    }
    if not doc:
        return check, None
    doc_id = doc.get("doc_id", "")
    check["doc_id"] = doc_id
    check["title"] = doc.get("title", "")
    pages_total = int(doc.get("pages") or 0)
    page = ref.get("page")
    if page is not None and pages_total and (page < 1 or page > pages_total):
        check["status"] = "halaman_tidak_valid"
        return check, None
    chunks = _chunk_list(chunks_by_doc, doc_id, page)
    best_chunk = None
    best_score = 0.0
    for chunk in chunks:
        score = _overlap(claim_text, str(chunk.get("text") or ""))
        if score > best_score:
            best_score = score
            best_chunk = chunk
    check["match_score"] = best_score
    if best_chunk is not None and best_score >= 0.12:
        check["status"] = "terverifikasi"
        evidence = {
            "doc_id": doc_id,
            "chunk_id": best_chunk.get("id"),
            "page": int(best_chunk.get("page") or page or 1),
            "quote": str(best_chunk.get("text") or "")[:1200],
            "match_score": best_score,
            "relation": "mendukung",
            "doc_title": doc.get("title", ""),
        }
        return check, evidence
    if best_chunk is not None and best_score >= 0.05:
        check["status"] = "lemah"
        evidence = {
            "doc_id": doc_id,
            "chunk_id": best_chunk.get("id"),
            "page": int(best_chunk.get("page") or page or 1),
            "quote": str(best_chunk.get("text") or "")[:1200],
            "match_score": best_score,
            "relation": "mendukung",
            "doc_title": doc.get("title", ""),
        }
        return check, evidence
    check["status"] = "tidak_cocok"
    return check, None


def _match_saved_evidence(claim_text: str, snippets: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    matched: List[Dict[str, Any]] = []
    for snippet in snippets or []:
        quote = str(snippet.get("quote") or "")
        score = _overlap(claim_text, quote)
        if score >= 0.22:
            matched.append({
                "doc_id": snippet.get("doc_id"),
                "chunk_id": snippet.get("chunk_id"),
                "page": snippet.get("page"),
                "quote": quote[:1200],
                "match_score": score,
                "relation": "mendukung",
                "snippet_id": snippet.get("id"),
                "doc_title": snippet.get("doc_title", ""),
            })
    matched.sort(key=lambda e: float(e.get("match_score") or 0), reverse=True)
    return matched[:3]


def _verify_claim(claim: Dict[str, str], *, docs: List[Dict[str, Any]],
                  chunks_by_doc: Dict[str, List[Dict[str, Any]]],
                  snippets: List[Dict[str, Any]], evidence: Any) -> Dict[str, Any]:
    text = claim["text"]
    numeric = verify_numbers(text, evidence) if evidence is not None else {
        "total": 0, "supported": 0, "ratio": 1.0, "unsupported": [],
    }
    numeric_total = int(numeric.get("total") or 0)
    numeric_ok = True if numeric_total == 0 else (numeric.get("ratio", 1.0) >= 0.999)
    refs = extract_citations(text)
    checks: List[Dict[str, Any]] = []
    ev_items: List[Dict[str, Any]] = []
    for ref in refs:
        check, ev = _check_citation(ref, text, docs, chunks_by_doc)
        checks.append(check)
        if ev:
            ev_items.append(ev)
    saved_matches = _match_saved_evidence(text, snippets)
    if saved_matches:
        existing_ids = {(e.get("doc_id"), e.get("chunk_id"), e.get("page")) for e in ev_items}
        for ev in saved_matches:
            key = (ev.get("doc_id"), ev.get("chunk_id"), ev.get("page"))
            if key not in existing_ids:
                ev_items.append(ev)
                existing_ids.add(key)
    strong_citation = any(c["status"] == "terverifikasi" for c in checks)
    weak_citation = any(c["status"] == "lemah" for c in checks)
    doc_found = any(c["status"] != "tidak_ditemukan" for c in checks)
    has_saved = bool(saved_matches)

    if refs:
        evidence_kind = "jurnal"
        if strong_citation:
            status = "didukung"
        elif weak_citation or has_saved:
            status = "sebagian"
        elif doc_found:
            status = "perlu_ditinjau"
        else:
            status = "tidak_didukung"
        if not numeric_ok:
            if status == "didukung":
                status = "sebagian"
            elif status in ("sebagian", "perlu_ditinjau"):
                status = "tidak_didukung"
    elif numeric_total > 0:
        evidence_kind = "data"
        status = "didukung" if numeric_ok else "tidak_didukung"
    elif has_saved:
        evidence_kind = "bukti_tersimpan"
        status = "sebagian"
    else:
        evidence_kind = "tidak_ada"
        status = "belum_cukup_bukti"

    if not refs and not numeric_total and not has_saved:
        confidence = 0.0
    elif status == "didukung":
        confidence = 0.9 if not checks else min(1.0, 0.55 + max(float(c.get("match_score") or 0.12) for c in checks))
    elif status == "sebagian":
        confidence = 0.55
    elif status == "perlu_ditinjau":
        confidence = 0.35
    else:
        confidence = 0.1

    return {
        "text": text,
        "section": claim.get("section") or "",
        "status": status,
        "status_label": STATUS_LABELS.get(status, status),
        "numeric_ok": numeric_ok if numeric_total > 0 else None,
        "numeric": numeric,
        "citation_count": len(refs),
        "citations": checks,
        "evidence_kind": evidence_kind,
        "evidence": ev_items[:5],
        "confidence": round(float(confidence), 4),
    }


def summarize_claims(claims: List[Dict[str, Any]]) -> Dict[str, Any]:
    counts: Dict[str, int] = {k: 0 for k in STATUS_LABELS}
    for claim in claims:
        status = str(claim.get("status") or "belum_cukup_bukti")
        counts[status] = counts.get(status, 0) + 1
    total = len(claims)
    supported = counts.get("didukung", 0)
    partial = counts.get("sebagian", 0)
    review = counts.get("perlu_ditinjau", 0)
    unsupported = counts.get("tidak_didukung", 0)
    insufficient = counts.get("belum_cukup_bukti", 0)
    if total == 0:
        level = "belum_cukup_bukti"
    elif unsupported == 0 and review == 0 and (supported + partial) >= max(1, int(0.6 * total)) and (supported / total) >= 0.5:
        level = "bukti_kuat"
    elif (supported + partial) > 0:
        level = "ketidakpastian"
    else:
        level = "belum_cukup_bukti"
    return {
        "total": total,
        "didukung": supported,
        "sebagian": partial,
        "perlu_ditinjau": review,
        "tidak_didukung": unsupported,
        "belum_cukup_bukti": insufficient,
        "supported_ratio": round((supported + 0.5 * partial) / total, 4) if total else 0.0,
        "uncertainty_level": level,
        "uncertainty_label": {
            "bukti_kuat": "Bukti kuat",
            "ketidakpastian": "Masih ada ketidakpastian",
            "belum_cukup_bukti": "Belum cukup bukti",
        }.get(level, level),
    }


def _collect_docs(store: Any) -> Tuple[List[Dict[str, Any]], Dict[str, List[Dict[str, Any]]]]:
    if store is None:
        return [], {}
    try:
        snap = store.research_snapshot()
    except Exception:
        return [], {}
    docs = list(snap.get("documents") or [])
    chunks_by_doc: Dict[str, List[Dict[str, Any]]] = {}
    for chunk in snap.get("chunks") or []:
        chunks_by_doc.setdefault(str(chunk.get("doc_id") or ""), []).append(chunk)
    return docs, chunks_by_doc


def verify_text_claims(text: str, *, evidence: Any = None, store: Any = None,
                       snippets: Optional[List[Dict[str, Any]]] = None) -> Dict[str, Any]:
    docs, chunks_by_doc = _collect_docs(store)
    results: List[Dict[str, Any]] = []
    citation_checks: List[Dict[str, Any]] = []
    for claim in split_claims(text):
        result = _verify_claim(
            claim, docs=docs, chunks_by_doc=chunks_by_doc,
            snippets=snippets or [], evidence=evidence,
        )
        results.append(result)
        for check in result.get("citations") or []:
            citation_checks.append({**check, "claim": result["text"][:200]})
    summary = summarize_claims(results)
    return {
        "claims": results,
        "claim_summary": summary,
        "citation_checks": citation_checks,
        "uncertainty_level": summary["uncertainty_level"],
        "uncertainty_label": summary["uncertainty_label"],
    }
