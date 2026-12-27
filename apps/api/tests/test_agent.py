from __future__ import annotations

import json

import pytest

from datalab import agent
from datalab import sandbox


def test_extract_analysis_blocks_variants():
    text = "Saya cek dulu.\n```analysis\nprint(df.shape)\n```\nSelesai."
    assert agent.extract_analysis_blocks(text) == ["print(df.shape)"]
    assert agent.extract_analysis_blocks("```python\nprint(1)\n```") == ["print(1)"]
    final = "Berikut kode untukmu:\n```python\nprint(1)\n```\nSemoga membantu."
    assert agent.extract_analysis_blocks(final) == []
    assert agent.extract_analysis_blocks("```analysis\nprint(2)\n") == ["print(2)"]
    assert agent.extract_analysis_blocks("Tidak ada kode.") == []


def test_clean_final_strips_analysis_blocks():
    raw = "```analysis\nprint(1)\n```\nJawaban akhir **penting**."
    assert agent.clean_final(raw) == "Jawaban akhir **penting**."
    assert agent.clean_final("Hanya teks") == "Hanya teks"


def test_dsml_tool_call_markup_parsed_and_stripped():
    p = "\uff5c"
    tag = lambda name: f"<{p}DSML{p} {name}>"
    end = lambda name: f"</{p}DSML{p} {name}>"
    dsml = (
        tag("calls") + "\n" + tag('invoke name="shell"') + "\n"
        + tag('parameter name="command"') + "print(df.shape)\n"
        + end("parameter") + "\n" + end("invoke") + "\n" + end("calls")
    )
    assert agent.extract_analysis_blocks(dsml) == ["print(df.shape)"]
    assert agent.clean_final(dsml) == ""
    mixed = "Saya cek dulu.\n" + dsml + "\nSelesai."
    assert agent.extract_analysis_blocks(mixed) == ["print(df.shape)"]
    assert agent.clean_final(mixed) == "Saya cek dulu.\n\nSelesai."


def test_analysis_loop_executes_dsml_tool_call(monkeypatch, small_dataset):
    p = "\uff5c"
    tag = lambda name: f"<{p}DSML{p} {name}>"
    end = lambda name: f"</{p}DSML{p} {name}>"
    dsml = (
        tag("calls") + "\n" + tag('invoke name="shell"') + "\n"
        + tag('parameter name="command"') + "print(df.shape)\n"
        + end("parameter") + "\n" + end("invoke") + "\n" + end("calls")
    )
    calls = []

    def fake_chat(model, messages):
        calls.append(messages)
        if len(calls) == 1:
            return dsml
        return "Jawaban akhir: data memiliki 8 baris."

    monkeypatch.setattr(agent, "_chat", fake_chat)
    out = agent.run_analysis(
        dataset=small_dataset, summary="ringkasan", question="Berapa baris?",
        model="model-uji", max_steps=2,
    )
    assert len(out["steps"]) == 1 and out["steps"][0]["ok"]
    assert "(8, 8)" in out["steps"][0]["stdout"] or "8, 8" in out["steps"][0]["stdout"]
    assert out["content"] == "Jawaban akhir: data memiliki 8 baris."


def test_analysis_loop_executes_and_feeds_back(monkeypatch, small_dataset):
    calls = []

    def fake_chat(model, messages):
        calls.append(messages)
        if len(calls) == 1:
            return "```analysis\nprint(df.shape)\n```"
        return "Jawaban akhir: data memiliki 8 baris."

    monkeypatch.setattr(agent, "_chat", fake_chat)
    events = []
    out = agent.run_analysis(
        dataset=small_dataset, summary="ringkasan", question="Berapa baris?",
        history=[{"role": "user", "content": "halo"}, {"role": "assistant", "content": "hai"}],
        model="model-uji", on_event=events.append,
    )
    assert out["content"] == "Jawaban akhir: data memiliki 8 baris."
    assert len(out["steps"]) == 1 and out["steps"][0]["ok"]
    assert "8, 8" in out["steps"][0]["stdout"] or "(8, 8)" in out["steps"][0]["stdout"]
    assert events and events[0]["type"] == "step"
    second = calls[1]
    assert second[0]["role"] == "system" and "ringkasan" in second[0]["content"]
    assert any(m["role"] == "user" and "HASIL EKSEKUSI KODE" in m["content"] for m in second)
    assert any("8" in m["content"] for m in second if m["role"] == "user" and "HASIL EKSEKUSI" in m["content"])


def test_analysis_loop_stops_at_max_steps(monkeypatch, small_dataset):
    responses = iter([
        "```analysis\nprint(1)\n```",
        "```analysis\nprint(2)\n```",
        "```analysis\nprint(3)\n```",
        "Jawaban final setelah batas.",
    ])
    calls = []

    def fake_chat(model, messages):
        calls.append(messages)
        return next(responses)

    monkeypatch.setattr(agent, "_chat", fake_chat)
    out = agent.run_analysis(
        dataset=small_dataset, summary="s", question="q", model="m", max_steps=2,
    )
    assert out["content"] == "Jawaban final setelah batas."
    assert len(out["steps"]) == 2
    assert "Batas 2 eksekusi" in calls[-1][-1]["content"]


def test_sandbox_unavailable_becomes_agent_error(monkeypatch, small_dataset):
    monkeypatch.setattr(agent, "_chat", lambda m, msgs: "```analysis\nprint(1)\n```")
    monkeypatch.setattr(sandbox, "bwrap_available", lambda: False)
    with pytest.raises(agent.AgentError):
        agent.run_analysis(dataset=small_dataset, summary="s", question="q", model="m")


def test_generate_report_uses_report_instructions(monkeypatch, small_dataset):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"content": "## Ringkasan Eksekutif\nIsi", "steps": [], "figures": [], "model": kwargs["model"]}

    monkeypatch.setattr(agent, "run_analysis", fake_run)
    out = agent.generate_report(dataset=small_dataset, summary="s", title="Laporan X", model="m", extra_context="{}")
    assert out["content"].startswith("## Ringkasan")
    assert "TUGAS PEMBUATAN LAPORAN" in captured["extra_instructions"]
    assert "Laporan X" in captured["question"]


def test_choose_algorithms_parses_json_and_fallback(monkeypatch):
    raw = (
        '{"algorithms": ["Random Forest", "extra trees", "Algoritma Karangan"], '
        '"reason": "Cocok untuk data campuran.", '
        '"per_algoritma": {"Random Forest": "Kuat dan stabil."}}'
    )
    monkeypatch.setattr(agent, "_chat", lambda m, msgs: "Berikut pilihan saya:\n```json\n" + raw + "\n```")
    out = agent.choose_algorithms(
        task="classification", target="kategori",
        available=["Logistic Regression", "Random Forest", "Extra Trees"],
        summary="ringkasan", model="m",
    )
    assert out["algorithms"] == ["Random Forest", "Extra Trees"]
    assert out["source"] == "ai" and out["reason"] == "Cocok untuk data campuran."
    assert out["per_algoritma"]["Random Forest"] == "Kuat dan stabil."

    def failing(model, messages):
        raise agent.AgentError("koneksi gagal")

    monkeypatch.setattr(agent, "_chat", failing)
    fallback = agent.choose_algorithms(
        task="regression", target="y",
        available=["Ridge", "Random Forest", "Extra Trees"], summary="s", model="m",
    )
    assert fallback["source"] == "fallback"
    assert fallback["algorithms"] == ["Ridge", "Random Forest"]
    assert "koneksi gagal" in fallback["reason"]


def test_suggest_target_validates_candidates(monkeypatch):
    monkeypatch.setattr(agent, "_chat", lambda m, msgs: '{"target": "skor", "reason": "Paling penting."}')
    out = agent.suggest_target(candidates=[{"name": "skor", "kind": "numeric"}], summary="s", model="m")
    assert out["target"] == "skor" and out["source"] == "ai" and out["reason"] == "Paling penting."

    monkeypatch.setattr(agent, "_chat", lambda m, msgs: '{"target": "kolom_asing", "reason": "x"}')
    assert agent.suggest_target(candidates=[{"name": "skor", "kind": "numeric"}], summary="s", model="m") is None


def test_generate_refinery_insights_uses_instructions(monkeypatch, small_dataset):
    captured = {}

    def fake_run(**kwargs):
        captured.update(kwargs)
        return {"content": "## Insight Utama\nIsi", "steps": [], "figures": [], "model": kwargs["model"]}

    monkeypatch.setattr(agent, "run_analysis", fake_run)
    out = agent.generate_refinery_insights(
        dataset=small_dataset, summary="s", target="rating", context='{"token": "bagus"}', model="m",
    )
    assert out["content"].startswith("## Insight")
    assert "TUGAS OLAH DATA MANDIRI" in captured["extra_instructions"]
    assert "rating" in captured["question"] and '{"token": "bagus"}' in captured["question"]


def test_list_models_fallback(monkeypatch):
    class Boom:
        def list(self):
            raise RuntimeError("down")

    class FakeClient:
        models = Boom()

    monkeypatch.setattr(agent, "_client", lambda: FakeClient())
    monkeypatch.setattr(agent, "_models_cache", {"ts": 0.0, "ids": []})
    assert agent.list_models(force=True) == [agent.config.MODEL_NAME]


class _FakeBadRequest(Exception):
    pass


class _FakeMessage:
    def __init__(self, content=None, tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls


class _FakeChoice:
    def __init__(self, message, finish_reason="stop"):
        self.message = message
        self.finish_reason = finish_reason


class _FakeResp:
    def __init__(self, choice):
        self.choices = [choice]


def _fake_client(handler):
    calls = []

    class Completions:
        def create(self, **kwargs):
            calls.append(kwargs)
            return handler(kwargs)

    class Chat:
        completions = Completions()

    class Client:
        chat = Chat()

    return Client(), calls


def test_chat_disables_tools_for_oc_models(monkeypatch):
    client, calls = _fake_client(lambda kw: _FakeResp(_FakeChoice(_FakeMessage(content="Halo"))))
    monkeypatch.setattr(agent, "_client", lambda: client)
    msgs = [{"role": "user", "content": "Hai"}]
    assert agent._chat("oc/deepseek-v4.1-flash-free", msgs) == "Halo"
    assert calls[0]["tool_choice"] == "none"

    client2, calls2 = _fake_client(lambda kw: _FakeResp(_FakeChoice(_FakeMessage(content="Halo"))))
    monkeypatch.setattr(agent, "_client", lambda: client2)
    assert agent._chat("inferway/model-lain", msgs) == "Halo"
    assert "tool_choice" not in calls2[0]


def test_chat_retries_empty_tool_calls_with_nudge(monkeypatch):
    sleeps = []
    monkeypatch.setattr(agent.time, "sleep", lambda s: sleeps.append(s))
    state = {"n": 0}

    def handler(kw):
        state["n"] += 1
        if state["n"] == 1:
            return _FakeResp(_FakeChoice(_FakeMessage(content=None, tool_calls=[{"id": "x"}]), finish_reason="tool_calls"))
        return _FakeResp(_FakeChoice(_FakeMessage(content="Jawaban akhir.")))

    client, calls = _fake_client(handler)
    monkeypatch.setattr(agent, "_client", lambda: client)
    msgs = [{"role": "user", "content": "Apa polanya?"}]
    assert agent._chat("oc/deepseek-v4.1-flash-free", msgs) == "Jawaban akhir."
    assert len(calls) == 2
    assert all(c["tool_choice"] == "none" for c in calls)
    assert "jangan memanggil" in calls[1]["messages"][-1]["content"]
    assert msgs[0]["content"] == "Apa polanya?"
    assert sleeps == [0.7]


def test_chat_raises_clear_error_after_only_tool_calls(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    client, calls = _fake_client(
        lambda kw: _FakeResp(_FakeChoice(_FakeMessage(content="", tool_calls=[{"id": "x"}]), finish_reason="tool_calls"))
    )
    monkeypatch.setattr(agent, "_client", lambda: client)
    with pytest.raises(agent.AgentError) as info:
        agent._chat("oc/deepseek-v4.1-flash-free", [{"role": "user", "content": "Hai"}])
    assert len(calls) == 4
    assert "panggilan tool" in str(info.value)
    assert "Coba ulangi atau ganti model" in str(info.value)


def test_chat_falls_back_when_tool_choice_rejected(monkeypatch):
    monkeypatch.setattr(agent.time, "sleep", lambda s: None)
    monkeypatch.setattr(agent, "BadRequestError", _FakeBadRequest)

    def handler(kw):
        if "tool_choice" in kw:
            raise _FakeBadRequest("Error code: 400 - only \"auto\" is supported for tool_choice")
        return _FakeResp(_FakeChoice(_FakeMessage(content="Tanpa tool_choice.")))

    client, calls = _fake_client(handler)
    monkeypatch.setattr(agent, "_client", lambda: client)
    out = agent._chat("oc/muse-ember-1.1-free", [{"role": "user", "content": "Hai"}])
    assert out == "Tanpa tool_choice."
    assert len(calls) == 2 and "tool_choice" in calls[0] and "tool_choice" not in calls[1]


def test_friendly_error_includes_rate_limit_detail():
    from openai import RateLimitError

    body = {"type": "error", "error": {"type": "FreeUsageLimitError", "message": "Free usage limit reached."}}

    from types import SimpleNamespace

    req = SimpleNamespace(headers={})

    class FakeResponse:
        status_code = 429
        headers = {}
        request = req
        history: list = []
        next_request = None

        def json(self):
            return body

    exc = RateLimitError("rate limited", response=FakeResponse(), body=body)
    msg = agent._friendly_error(exc)
    assert "Free usage limit reached." in msg
    assert "Kuota gratis" in msg
