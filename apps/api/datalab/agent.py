from __future__ import annotations

import json
import re
import time
from datetime import date
from typing import Any, Callable

from openai import (
    APIConnectionError, APIStatusError, APITimeoutError, AuthenticationError,
    BadRequestError, OpenAI, RateLimitError,
)

from . import config
from . import sandbox

MODEL_NAME_DEFAULT = config.AI_MODEL

AnalysisEvent = Callable[[dict[str, Any]], None]
_ANALYSIS_RE = re.compile(r"```(?:analysis|py-analysis)[ \t]*\r?\n(.*?)```", re.S | re.I)
_UNCLOSED_ANALYSIS_RE = re.compile(r"```(?:analysis|py-analysis)[ \t]*\r?\n(.*)$", re.S | re.I)
_PY_BLOCK_RE = re.compile(r"```(?:python|py)[ \t]*\r?\n(.*?)```", re.S | re.I)
_DSML_CALLS_RE = re.compile(
    r"<[|｜]\s*DSML\s*[|｜]\s*(?:function_)?calls\s*>(.*?)</[|｜]\s*DSML\s*[|｜]\s*(?:function_)?calls\s*>",
    re.S | re.I,
)
_DSML_INVOKE_RE = re.compile(
    r"<[|｜]\s*DSML\s*[|｜]\s*invoke\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</[|｜]\s*DSML\s*[|｜]\s*invoke\s*>",
    re.S | re.I,
)
_DSML_PARAM_RE = re.compile(
    r"<[|｜]\s*DSML\s*[|｜]\s*parameter\s+name=[\"']([^\"']+)[\"']\s*>(.*?)</[|｜]\s*DSML\s*[|｜]\s*parameter\s*>",
    re.S | re.I,
)
_DSML_TAG_RE = re.compile(r"</?[|｜]\s*DSML\s*[|｜][^>]*>", re.I)
_CODE_TOOL_NAMES = {"shell", "analysis", "python", "run_python", "execute", "code"}

REPORT_INSTRUCTIONS = """
=== TUGAS PEMBUATAN LAPORAN ===
Susun laporan analisis data yang profesional dalam Bahasa Indonesia, berdasarkan data dan hasil komputasi.
Laporan akhir WAJIB memakai struktur Markdown berikut (heading level 2):
## Ringkasan Eksekutif
## Gambaran Data dan Kualitas Data
## Temuan Utama
## Analisis Mendalam
## Rekomendasi
## Metodologi

Aturan laporan:
- Gunakan angka aktual yang dihitung lewat kode atau yang tercantum pada ringkasan/konteks. Jangan mengarang angka.
- Temuan Utama harus berisi minimal 3 temuan konkret dengan angka pendukung; tabel Markdown boleh dipakai.
- Analisis Mendalam: bahas pola, korelasi, segmen, tren waktu, atau analisis teks (mis. TF-IDF) yang relevan.
- Rekomendasi harus spesifik dan bisa ditindaklanjuti.
- Jangan menulis blok ```analysis pada laporan akhir. Jangan menulis gambar Markdown (![...]) atau tag HTML; grafik dilampirkan otomatis oleh sistem.
- Jangan menulis heading level 1 (#) karena judul sudah ditambahkan sistem.
- Panjang laporan sekitar 700-1500 kata.
"""


REFINERY_INSTRUCTIONS = """
=== TUGAS OLAH DATA MANDIRI ===
Kamu diminta mengolah data mentah menjadi informasi penting yang akurat dan bisa ditindaklanjuti.
Hasil komputasi sistem (pembersihan, tokenisasi/TF-IDF, feature importance) sudah tersedia di konteks pertanyaan; gunakan angka-angka itu sebagai acuan dan verifikasi dengan sandbox bila perlu.

Susun jawaban akhir dalam Bahasa Indonesia dengan struktur Markdown level 2 berikut:
## Insight Utama
## Pola dan Hubungan
## Analisis Teks dan Fitur
## Kualitas Data dan Rekomendasi

Aturan:
- Insight Utama: minimal 4 temuan konkret dengan angka pendukung dari data (bukan perkiraan).
- Pola dan Hubungan: bahas korelasi, perbedaan kelompok/segmen, tren waktu, atau anomali yang terverifikasi lewat kode.
- Analisis Teks dan Fitur: interpretasikan kata kunci/token teratas, topik teks, dan fitur paling berpengaruh terhadap target.
- Kualitas Data dan Rekomendasi: sebutkan dampak pembersihan data dan langkah lanjutan yang spesifik.
- Jangan menulis blok ```analysis pada jawaban akhir, gambar Markdown (![...]), atau tag HTML; grafik dilampirkan otomatis oleh sistem.
- Jangan menulis heading level 1 (#) karena judul sudah ditambahkan sistem.
- Panjang jawaban sekitar 600-1200 kata.
"""


class AgentError(RuntimeError):
    pass


_models_cache: dict[str, Any] = {"ts": 0.0, "ids": []}


def _client() -> OpenAI:
    if not config.API_KEY:
        raise AgentError(
            "API_KEY belum diisi di .env. Untuk 9Router lokal, isi dengan API key dari dashboard 9Router."
        )
    return OpenAI(base_url=config.BASE_URL, api_key=config.API_KEY, timeout=240.0, max_retries=1)


def _error_detail(exc: APIStatusError) -> str:
    detail = ""
    try:
        body = exc.response.json()
        if isinstance(body, dict):
            err = body.get("error", {})
            if isinstance(err, dict):
                detail = str(err.get("message", "") or err.get("type", ""))
            elif err:
                detail = str(err)
    except Exception:
        detail = ""
    return (detail or str(getattr(exc, "message", "") or ""))[:300]


def _friendly_error(exc: Exception) -> str:
    if isinstance(exc, AuthenticationError):
        return "Autentikasi ke LLM gagal. Periksa API_KEY di .env (harus sesuai API key 9Router/OpenRouter)."
    if isinstance(exc, APIConnectionError):
        return f"Tidak dapat terhubung ke {config.BASE_URL}. Pastikan 9Router sudah berjalan."
    if isinstance(exc, APITimeoutError):
        return "LLM tidak merespons dalam batas waktu. Coba lagi atau pilih model yang lebih cepat."
    if isinstance(exc, RateLimitError):
        detail = _error_detail(exc)
        hint = ""
        if "free" in detail.lower() and "limit" in detail.lower():
            hint = " Kuota gratis model ini sedang habis — ganti model di sidebar atau tunggu beberapa saat."
        return f"Permintaan ditolak karena rate limit/kuota model.{(' ' + detail) if detail else ''}{hint}"
    if isinstance(exc, APIStatusError):
        detail = _error_detail(exc)
        hint = ""
        if exc.status_code == 404:
            hint = " Model mungkin tidak tersedia — pilih model lain di sidebar."
        return f"LLM mengembalikan error {exc.status_code}.{(' ' + detail) if detail else ''}{hint}"
    return f"Terjadi kesalahan saat memanggil LLM: {type(exc).__name__}: {str(exc)[:300]}"


def list_models(force: bool = False) -> list[str]:
    now = time.time()
    if not force and _models_cache["ids"] and now - _models_cache["ts"] < 300:
        return list(_models_cache["ids"])
    ids: list[str] = []
    try:
        for m in _client().models.list().data:
            mid = getattr(m, "id", None)
            if mid and mid not in ids:
                ids.append(mid)
    except Exception:
        ids = []
    if not ids:
        ids = [config.MODEL_NAME]
    elif config.MODEL_NAME in ids:
        ids.remove(config.MODEL_NAME)
        ids.insert(0, config.MODEL_NAME)
    _models_cache.update({"ts": now, "ids": ids})
    return list(ids)


def _chat(model: str, messages: list[dict[str, str]]) -> str:
    last_note = ""
    attempts = 4
    use_tool_choice = str(model).startswith("oc/")
    nudge = (
        "\n\n(Catatan sistem: jawab langsung dalam teks biasa; jangan memanggil "
        "tool/shell dan jangan menulis markup tool-call. Bila perlu menjalankan "
        "kode analisis, tulis blok ```analysis ... ```.)"
    )
    for attempt in range(attempts):
        req_messages = [dict(m) for m in messages]
        if attempt > 0 and req_messages and req_messages[-1].get("role") == "user":
            req_messages[-1]["content"] = str(req_messages[-1].get("content", "")) + nudge
        try:
            kwargs: dict[str, Any] = {"model": model, "messages": req_messages}
            if use_tool_choice:
                kwargs["tool_choice"] = "none"
            try:
                resp = _client().chat.completions.create(**kwargs)
            except BadRequestError as exc:
                if use_tool_choice and "tool_choice" in str(exc).lower():
                    use_tool_choice = False
                    resp = _client().chat.completions.create(model=model, messages=req_messages)
                else:
                    raise
        except AgentError:
            raise
        except Exception as exc:
            raise AgentError(_friendly_error(exc)) from exc
        if not resp.choices:
            last_note = "LLM tidak mengembalikan pilihan jawaban."
        else:
            choice = resp.choices[0]
            content = choice.message.content
            if isinstance(content, list):
                parts = []
                for part in content:
                    if isinstance(part, dict):
                        parts.append(str(part.get("text", "")))
                    else:
                        parts.append(str(getattr(part, "text", part)))
                content = "".join(parts)
            text = (content or "").strip()
            if text and (_strip_dsml(text) or _dsml_code_calls(text)):
                return text
            tool_calls = getattr(choice.message, "tool_calls", None) or []
            finish_reason = getattr(choice, "finish_reason", "") or ""
            if tool_calls:
                last_note = "LLM hanya mengembalikan panggilan tool tanpa teks jawaban."
            elif finish_reason == "length":
                last_note = "LLM mengembalikan jawaban kosong karena batas token tercapai."
            else:
                last_note = "LLM mengembalikan jawaban kosong."
        if attempt < attempts - 1:
            time.sleep(0.7 * (attempt + 1))
    raise AgentError(f"{last_note} Coba ulangi atau ganti model.")


def _dsml_tool_calls(text: str) -> list[tuple[str, dict[str, str]]]:
    calls: list[tuple[str, dict[str, str]]] = []
    for block in _DSML_CALLS_RE.findall(text or ""):
        for name, body in _DSML_INVOKE_RE.findall(block):
            params = {pname.strip(): pbody.strip() for pname, pbody in _DSML_PARAM_RE.findall(body)}
            calls.append((name.strip(), params))
    return calls


def _dsml_code_calls(text: str) -> list[str]:
    codes: list[str] = []
    for name, params in _dsml_tool_calls(text):
        if name.lower() not in _CODE_TOOL_NAMES:
            continue
        code = (params.get("command") or params.get("code") or next(iter(params.values()), "")).strip()
        if code:
            codes.append(code)
    return codes


def _strip_dsml(text: str) -> str:
    cleaned = _DSML_CALLS_RE.sub("", text or "")
    cleaned = _DSML_TAG_RE.sub("", cleaned)
    cleaned = re.sub(r"<[|｜]\s*DSML\s*[|｜][^>]*>.*?$", "", cleaned, flags=re.S | re.I)
    return cleaned.strip()


def clean_final(text: str) -> str:
    return _strip_dsml(_ANALYSIS_RE.sub("", text or "")).strip()


def extract_analysis_blocks(text: str) -> list[str]:
    blocks = [m.group(1).strip() for m in _ANALYSIS_RE.finditer(text) if m.group(1).strip()]
    if blocks:
        return blocks
    dsml_codes = _dsml_code_calls(text)
    if dsml_codes:
        return dsml_codes
    m = _UNCLOSED_ANALYSIS_RE.search(text)
    if m and "```" not in m.group(1):
        code = m.group(1).strip()
        if code:
            return [code]
    py_blocks = [m.group(1).strip() for m in _PY_BLOCK_RE.finditer(text) if m.group(1).strip()]
    if py_blocks:
        remainder = _PY_BLOCK_RE.sub("", text).strip()
        if not remainder or re.fullmatch(r"[\s.:`*_\-]*", remainder):
            return py_blocks
    return []


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def build_system_prompt(dataset_summary: str, *, max_steps: int, extra_instructions: str = "") -> str:
    today = date.today().strftime("%d %B %Y")
    prompt = f"""Kamu adalah AI Data Analyst pribadi yang teliti, akurat, dan komunikatif. Hari ini {today}. Jawab dalam Bahasa Indonesia.

=== RINGKASAN DATASET ===
{dataset_summary}

=== CARA KERJA SANDBOX ===
Kamu dapat menjalankan kode Python pada dataframe `df` (salinan persis dataset) melalui sandbox.
Setiap eksekusi dimulai dengan `df` yang baru dimuat; variabel TIDAK bertahan antar eksekusi.

1. Bila perlu menghitung apa pun dari data (statistik, korelasi, groupby, uji hipotesis, TF-IDF, model, dll.), balas HANYA dengan satu blok kode berpagar `analysis` seperti contoh ini:
```analysis
print(df.shape)
print(df.describe(include="all").T.head(10))
```
2. Sistem akan mengembalikan stdout/error/grafik. Gunakan hasilnya untuk langkah berikutnya atau untuk jawaban akhir.
3. Bila sudah cukup, tulis jawaban akhir yang jelas dan terstruktur (Markdown) TANPA blok ```analysis.
4. Blok ```python di jawaban akhir hanya untuk kode yang ingin ditunjukkan kepada pengguna; blok itu tidak dieksekusi.

=== ATURAN SANDBOX ===
- Tersedia: pandas (pd), numpy (np), matplotlib.pyplot (plt), sklearn, scipy, statsmodels, dan modul standar matematika/teks (math, re, json, collections, itertools, datetime, statistics, dll). `df` sudah dimuat.
- Dilarang: open(), os, sys, subprocess, akses file di luar data, dan akses internet (sandbox terisolasi).
- Cetak (`print`) hasil ringkas yang diperlukan. Output dipotong otomatis agar hemat token; jangan mencetak seluruh dataset.
- Grafik: buat dengan matplotlib. JANGAN panggil plt.show() atau plt.savefig(); figure otomatis disimpan dan ditampilkan ke pengguna. Beri judul dan label sumbu.
- Kolom tanggal bisa terbaca sebagai string; ubah dengan pd.to_datetime(..., errors="coerce") bila perlu.
- Maksimal {max_steps} eksekusi kode per pertanyaan. Buat setiap eksekusi padat dan informatif.
- Jangan mengarang angka. Semua angka harus berasal dari output eksekusi kode atau dari ringkasan dataset di atas.
- Bila pertanyaan tidak membutuhkan komputasi tambahan, langsung jawab tanpa blok analysis.
{extra_instructions}
"""
    return prompt


def _format_step_feedback(step_no: int, remaining: int, res: sandbox.SandboxResult) -> str:
    lines = [f"HASIL EKSEKUSI KODE (langkah {step_no}):"]
    if res.ok:
        lines.append("status: sukses")
        out = (res.stdout or "").strip()
        if out:
            lines.append("--- stdout ---")
            lines.append(out[:6000] + ("\n... [output dipotong]" if len(out) > 6000 else ""))
        if res.figures:
            lines.append("--- grafik ---")
            lines.append(f"{len(res.figures)} grafik berhasil dibuat dan ditampilkan ke pengguna.")
        if not out and not res.figures:
            lines.append("(tidak ada output; gunakan print() untuk melihat hasil)")
    else:
        lines.append("status: error")
        lines.append("--- error ---")
        lines.append((res.error or "Terjadi error tanpa pesan.")[:3000])
    lines.append(f"Sisa langkah eksekusi: {max(remaining, 0)}.")
    return "\n".join(lines)


def run_analysis(
    *,
    dataset: dict[str, Any],
    summary: str,
    question: str,
    history: list[dict[str, Any]] | None = None,
    model: str | None = None,
    df=None,
    on_event: AnalysisEvent | None = None,
    extra_instructions: str = "",
    max_steps: int | None = None,
) -> dict[str, Any]:
    model = model or config.AI_MODEL
    max_steps = int(max_steps or config.MAX_ANALYSIS_STEPS)
    if not question.strip():
        raise AgentError("Pertanyaan kosong.")

    messages: list[dict[str, str]] = [{
        "role": "system",
        "content": build_system_prompt(summary, max_steps=max_steps, extra_instructions=extra_instructions),
    }]
    for msg in (history or [])[-6:]:
        role = msg.get("role")
        content = (msg.get("content") or "").strip()
        if role in ("user", "assistant") and content:
            messages.append({"role": role, "content": content[:6000]})
    messages.append({"role": "user", "content": question})

    steps: list[dict[str, Any]] = []
    figures: list[str] = []
    content = ""
    step_no = 0

    def emit(event: dict[str, Any]) -> None:
        if on_event is not None:
            try:
                on_event(event)
            except Exception:
                pass

    for _ in range(max_steps + 1):
        raw = _chat(model, messages)
        blocks = extract_analysis_blocks(raw)

        if not blocks:
            content = clean_final(raw)
            break

        if step_no >= max_steps:
            messages.append({"role": "assistant", "content": raw})
            messages.append({
                "role": "user",
                "content": (
                    f"Batas {max_steps} eksekusi kode sudah tercapai. Jangan menulis blok ```analysis lagi. "
                    "Tulis jawaban akhir lengkap sekarang berdasarkan hasil yang sudah ada."
                ),
            })
            content = clean_final(_chat(model, messages))
            break

        results_text: list[str] = []
        for code in blocks[: max_steps - step_no]:
            step_no += 1
            try:
                res = sandbox.run_python(code, dataset, df)
            except sandbox.SandboxUnavailable as exc:
                raise AgentError(str(exc)) from exc
            step = {
                "index": step_no, "code": code, "ok": res.ok, "stdout": res.stdout,
                "error": res.error, "figures": res.figures, "elapsed": res.elapsed,
            }
            steps.append(step)
            figures.extend(res.figures)
            emit({"type": "step", **step})
            results_text.append(_format_step_feedback(step_no, max_steps - step_no, res))

        messages.append({"role": "assistant", "content": raw})
        messages.append({
            "role": "user",
            "content": "\n\n".join(results_text) + "\n\nLanjutkan: tulis blok ```analysis berikutnya bila masih perlu, atau tulis jawaban akhir.",
        })

    if not content:
        content = "Maaf, jawaban akhir belum berhasil disusun. Coba ulangi pertanyaan atau ganti model."
    return {"content": content, "steps": steps, "figures": _dedupe(figures), "model": model}


def generate_refinery_insights(
    *,
    dataset: dict[str, Any],
    summary: str,
    target: str,
    context: str,
    model: str | None = None,
    df=None,
    on_event: AnalysisEvent | None = None,
) -> dict[str, Any]:
    question = (
        f"Lakukan pengolahan data mandiri untuk dataset ini. Target analisis utama: `{target}`.\n\n"
        "=== KONTEKS HASIL KOMPUTASI SISTEM ===\n"
        f"{context}\n\n"
        "Gunakan blok ```analysis bila perlu untuk memeriksa ulang angka penting atau menggali pola tambahan "
        "(korelasi, uji statistik, TF-IDF, segmen, tren, anomali). "
        "Setelah cukup, tulis hasil olah data lengkap sesuai struktur yang diminta."
    )
    return run_analysis(
        dataset=dataset,
        df=df,
        summary=summary,
        question=question,
        history=[],
        model=model,
        on_event=on_event,
        extra_instructions=REFINERY_INSTRUCTIONS,
        max_steps=config.MAX_ANALYSIS_STEPS + 1,
    )


def _parse_json_object(text: str) -> dict[str, Any] | None:
    candidates: list[str] = []
    candidates.extend(m.group(1) for m in re.finditer(r"```(?:json)?[ \t]*\r?\n(.*?)```", text, re.S | re.I))
    candidates.append(text)
    for cand in candidates:
        cand = cand.strip()
        if not cand:
            continue
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        start, end = cand.find("{"), cand.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(cand[start:end + 1])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                pass
    return None


def choose_algorithms(
    *,
    task: str,
    target: str,
    available: list[str],
    summary: str = "",
    model: str | None = None,
    data_context: str = "",
) -> dict[str, Any]:
    if task in ("classification", "ordinal_classification"):
        defaults = ["Logistic Regression", "Random Forest"]
    elif task == "count_prediction":
        defaults = ["Poisson Gradient Boosting", "Random Forest"]
    else:
        defaults = ["Ridge", "Random Forest"]
    fallback = [a for a in defaults if a in available] or list(available[:2])
    result: dict[str, Any] = {
        "algorithms": fallback,
        "reason": "Algoritma default dipakai karena AI tidak memberi rekomendasi yang valid.",
        "per_algoritma": {},
        "source": "fallback",
    }
    if not available:
        return result
    model = model or config.AI_MODEL
    task_label = {
        "classification": "klasifikasi",
        "ordinal_classification": "klasifikasi ordinal",
        "regression": "regresi",
        "count_prediction": "prediksi jumlah (count)",
        "time_series_forecast": "peramalan time series",
    }.get(task, task)
    prompt = (
        "Pilih 2-3 algoritma machine learning scikit-learn yang paling cocok untuk dataset ini.\n"
        f"Tugas: {task_label}. Kolom target: `{target}`.\n"
        f"Daftar algoritma yang tersedia (WAJIB pilih nama persis dari daftar ini): {json.dumps(available)}\n\n"
        "Pertimbangkan: ukuran data, proporsi numerik vs kategorikal, adanya fitur teks, jumlah kelas, "
        "dan risiko overfitting. Sertakan minimal satu model pembanding yang sederhana.\n\n"
        "Balas HANYA JSON valid dengan format:\n"
        '{"algorithms": ["Nama Algoritma", "Nama Algoritma"], '
        '"reason": "alasan utama pemilihan (1-3 kalimat)", '
        '"per_algoritma": {"Nama Algoritma": "alasan singkat"}}\n\n'
        "=== RINGKASAN DATASET ===\n"
        f"{summary[:5000]}\n"
    )
    if data_context:
        prompt += f"\n=== KONTEKS TAMBAHAN ===\n{data_context[:1500]}\n"
    messages = [
        {"role": "system", "content": "Kamu adalah ilmuwan data senior yang teliti. Selalu balas hanya dengan JSON valid tanpa teks lain."},
        {"role": "user", "content": prompt},
    ]
    try:
        raw = _chat(model, messages)
    except AgentError as exc:
        result["reason"] = f"AI tidak tersedia ({exc}); memakai algoritma default."
        result["error"] = str(exc)
        return result
    obj = _parse_json_object(raw)
    if not obj:
        result["reason"] = "Jawaban AI tidak bisa dibaca sebagai JSON; memakai algoritma default."
        return result
    mapping = {a.lower(): a for a in available}
    chosen: list[str] = []
    names = obj.get("algorithms")
    for name in names if isinstance(names, list) else []:
        key = str(name).strip().lower()
        if key in mapping and mapping[key] not in chosen:
            chosen.append(mapping[key])
    reason = str(obj.get("reason") or "").strip()
    if not chosen:
        if reason:
            result["reason"] = reason[:800]
        return result
    per_raw = obj.get("per_algoritma") if isinstance(obj.get("per_algoritma"), dict) else {}
    per_clean: dict[str, str] = {}
    for k, v in per_raw.items():
        mapped = mapping.get(str(k).strip().lower())
        if mapped:
            per_clean[mapped] = str(v).strip()[:300]
    return {
        "algorithms": chosen[:4],
        "reason": reason[:800] or "Dipilih oleh AI berdasarkan karakteristik dataset.",
        "per_algoritma": per_clean,
        "source": "ai",
        "model": model,
    }


def suggest_target(
    *,
    candidates: list[dict[str, Any]],
    summary: str = "",
    model: str | None = None,
) -> dict[str, Any] | None:
    if not candidates:
        return None
    model = model or config.AI_MODEL
    names = [str(c["name"]) for c in candidates]
    lines = [
        f"- {c['name']} | jenis: {c.get('kind', '?')} | unik: {c.get('unique', '?')} | kosong: {c.get('null_pct', 0)}%"
        for c in candidates
    ]
    prompt = (
        "Pilih SATU kolom target yang paling bermakna untuk dianalisis/diprediksi dari dataset ini "
        "(misalnya skor kepuasan, jumlah penjualan, kategori, atau indikator penting lain). "
        "Jangan pilih kolom identitas/ID atau kolom teks bebas.\n\n"
        f"Kandidat kolom (WAJIB pilih nama persis dari daftar):\n" + "\n".join(lines) + "\n\n"
        "Balas HANYA JSON valid: "
        '{"target": "nama_kolom", "reason": "alasan singkat (1-2 kalimat)"}\n\n'
        "=== RINGKASAN DATASET ===\n"
        f"{summary[:4500]}\n"
    )
    try:
        raw = _chat(model, [
            {"role": "system", "content": "Kamu adalah analis data senior. Balas hanya JSON valid tanpa teks lain."},
            {"role": "user", "content": prompt},
        ])
    except AgentError:
        return None
    obj = _parse_json_object(raw)
    if not obj:
        return None
    target = str(obj.get("target") or "").strip()
    mapping = {n.lower(): n for n in names}
    picked = mapping.get(target.lower())
    if not picked:
        return None
    reason = str(obj.get("reason") or "").strip()[:600]
    return {"target": picked, "reason": reason or "Dipilih oleh AI sebagai target paling bermakna.", "source": "ai", "model": model}


def generate_report(
    *,
    dataset: dict[str, Any],
    summary: str,
    title: str,
    model: str | None = None,
    df=None,
    on_event: AnalysisEvent | None = None,
    extra_context: str = "",
) -> dict[str, Any]:
    context_block = f"\n=== KONTEKS TAMBAHAN (hasil Auto-ML / grafik) ===\n{extra_context}\n" if extra_context.strip() else ""
    question = (
        f'Buat laporan analisis data berjudul "{title}" untuk dataset ini.\n'
        "Lakukan verifikasi/perhitungan tambahan dengan blok ```analysis bila diperlukan agar setiap angka akurat. "
        "Setelah cukup, tulis laporan lengkap sesuai struktur yang diminta.\n"
        f"{context_block}"
    )
    result = run_analysis(
        dataset=dataset,
        df=df,
        summary=summary,
        question=question,
        history=[],
        model=model,
        on_event=on_event,
        extra_instructions=REPORT_INSTRUCTIONS,
        max_steps=config.MAX_ANALYSIS_STEPS + 2,
    )
    return result
