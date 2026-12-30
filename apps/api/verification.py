from __future__ import annotations

import json
import re
from typing import Any, Dict, List

_NUMBER_RE = re.compile(r"(?<![\w.])-?\d+(?:[.,]\d+)*%?")


def _number_candidates(token: str) -> List[float]:
    raw = token.replace("%", "").strip()
    if not raw:
        return []
    found: set[float] = set()
    try:
        found.add(float(raw))
    except ValueError:
        pass
    if "," in raw and "." in raw:
        try:
            found.add(float(raw.replace(".", "").replace(",", ".")))
        except ValueError:
            pass
        try:
            found.add(float(raw.replace(",", "")))
        except ValueError:
            pass
    elif "," in raw:
        parts = raw.split(",")
        if len(parts) == 2:
            try:
                found.add(float(parts[0] + "." + parts[1]))
            except ValueError:
                pass
            if len(parts[1]) == 3:
                try:
                    found.add(float(raw.replace(",", "")))
                except ValueError:
                    pass
    elif "." in raw and re.fullmatch(r"\d{1,3}(\.\d{3})+", raw):
        try:
            found.add(float(raw.replace(".", "")))
        except ValueError:
            pass
    return list(found)


def _to_number(token: str) -> float | None:
    candidates = _number_candidates(token)
    return candidates[0] if candidates else None


def extract_numbers(text: str) -> List[str]:
    seen = set()
    out: List[str] = []
    for match in _NUMBER_RE.findall(text or ""):
        token = match.strip()
        if token and token not in seen:
            seen.add(token)
            out.append(token)
    return out


def _evidence_numbers(payload: Any) -> set[float]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, default=str)
    values: set[float] = set()
    for token in re.findall(r"-?\d+(?:\.\d+)?", text):
        try:
            values.add(float(token))
        except ValueError:
            continue
    return values


def verify_numbers(answer: str, evidence: Any, *, tolerance: float = 0.01) -> Dict[str, Any]:
    numbers = extract_numbers(answer)
    evidence_values = _evidence_numbers(evidence)
    supported: List[str] = []
    unsupported: List[str] = []
    for token in numbers:
        if re.fullmatch(r"(19|20)\d{2}", token):
            continue
        values = _number_candidates(token)
        if not values:
            continue
        ok = any(
            abs(value - ref) <= max(tolerance, abs(ref) * 1e-4)
            for value in values
            for ref in evidence_values
        )
        if not ok and any(abs(value) < 10 for value in values) and "." not in token and "," not in token:
            ok = True
        if ok:
            supported.append(token)
        else:
            unsupported.append(token)
    total = len(supported) + len(unsupported)
    return {
        "total": total,
        "supported": len(supported),
        "ratio": round(len(supported) / total, 4) if total else 1.0,
        "unsupported": unsupported[:30],
    }


def verify_text_against_sources(answer: str, sources: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    citations = []
    for source in sources or []:
        title = str(source.get("title") or "").strip()
        if title and title.lower() in (answer or "").lower():
            citations.append({"title": title, "page": source.get("page"), "doc_id": source.get("doc_id")})
    return citations


def build_verification(answer: str, evidence: Any, sources: List[Dict[str, Any]] | None = None,
                       *, store: Any = None, snippets: List[Dict[str, Any]] | None = None) -> Dict[str, Any]:
    result = verify_numbers(answer, evidence)
    cited = verify_text_against_sources(answer, sources or [])
    result["citations_mentioned"] = cited
    result["level"] = "tinggi" if result["ratio"] >= 0.9 else ("sedang" if result["ratio"] >= 0.7 else "perlu ditinjau")
    try:
        from research.claims import verify_text_claims

        claim_result = verify_text_claims(answer, evidence=evidence, store=store, snippets=snippets or [])
        result["claims"] = claim_result["claims"]
        result["claim_summary"] = claim_result["claim_summary"]
        result["citation_checks"] = claim_result["citation_checks"]
        result["uncertainty_level"] = claim_result["uncertainty_level"]
        result["uncertainty_label"] = claim_result["uncertainty_label"]
    except Exception as exc:
        result.setdefault("claims", [])
        result.setdefault("claim_summary", {
            "total": 0, "didukung": 0, "sebagian": 0, "perlu_ditinjau": 0,
            "tidak_didukung": 0, "belum_cukup_bukti": 0, "supported_ratio": 0.0,
            "uncertainty_level": "belum_cukup_bukti", "uncertainty_label": "Belum cukup bukti",
        })
        result.setdefault("citation_checks", [])
        result.setdefault("uncertainty_level", "belum_cukup_bukti")
        result["claim_error"] = f"{type(exc).__name__}: {exc}"
    return result
