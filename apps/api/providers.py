from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from config import Settings, get_settings

logger = logging.getLogger(__name__)

PROVIDER_OLLAMA = "ollama"
PROVIDER_9ROUTER = "9router"
PROVIDER_OPENROUTER = "openrouter"
PROVIDERS = (PROVIDER_OLLAMA, PROVIDER_9ROUTER, PROVIDER_OPENROUTER)


def _normalize_tool_calls(calls: Any) -> List[Dict[str, Any]]:
    result: List[Dict[str, Any]] = []
    for call in calls or []:
        if not isinstance(call, dict):
            fn = getattr(call, "function", None)
            if fn is None:
                continue
            call = {"id": getattr(call, "id", None), "function": fn}
        fn = call.get("function") or {}
        if not isinstance(fn, dict):
            fn = {"name": getattr(fn, "name", ""), "arguments": getattr(fn, "arguments", {})}
        name = fn.get("name") or call.get("name") or ""
        if not name:
            continue
        args = fn.get("arguments", call.get("arguments", {}))
        if isinstance(args, str):
            try:
                args = json.loads(args)
            except Exception:
                pass
        result.append({
            "id": call.get("id") or f"call_{len(result)}",
            "type": "function",
            "function": {"name": name, "arguments": args},
        })
    return result


class BaseProvider:
    name = ""

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: Any = None,
    ) -> Dict[str, Any]:
        raise NotImplementedError

    def list_models(self) -> List[str]:
        raise NotImplementedError


class OllamaProvider(BaseProvider):
    name = PROVIDER_OLLAMA

    def __init__(self, settings: Optional[Settings] = None):
        self.settings = settings or get_settings()

    def _client(self):
        import ollama

        return ollama.Client(host=self.settings.ollama_host, timeout=self.settings.ollama_timeout)

    def list_models(self) -> List[str]:
        try:
            client = self._client()
            res = client.list()
            models = res.get("models", []) if isinstance(res, dict) else getattr(res, "models", []) or []
            names = []
            for item in models:
                name = item.get("model") or item.get("name") if isinstance(item, dict) else getattr(item, "model", None) or getattr(item, "name", None)
                if name:
                    names.append(str(name))
            return sorted(set(names))
        except Exception as exc:
            logger.warning("Gagal mengambil daftar model Ollama: %s", exc)
            return []

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: Any = None,
    ) -> Dict[str, Any]:
        client = self._client()
        try:
            kwargs: Dict[str, Any] = {"model": model, "messages": messages}
            if tools:
                kwargs["tools"] = tools
            if options:
                kwargs["options"] = options
            if keep_alive is not None:
                kwargs["keep_alive"] = keep_alive
            response = client.chat(**kwargs)
            raw = response.get("message") if isinstance(response, dict) else getattr(response, "message", response)
            if isinstance(raw, dict):
                data = raw
            else:
                data = {
                    "role": getattr(raw, "role", "assistant"),
                    "content": getattr(raw, "content", "") or "",
                    "tool_calls": getattr(raw, "tool_calls", None) or [],
                }
            return {
                "message": {
                    "role": "assistant",
                    "content": data.get("content") or "",
                    "tool_calls": _normalize_tool_calls(data.get("tool_calls")),
                }
            }
        finally:
            close = getattr(client, "close", None)
            if callable(close):
                try:
                    close()
                except Exception:
                    pass


class OpenAICompatProvider(BaseProvider):
    def __init__(self, name: str, base_url: str, api_key: str, settings: Optional[Settings] = None):
        self.name = name
        self.base_url = base_url
        self.api_key = api_key
        self.settings = settings or get_settings()

    def _client(self, timeout: Optional[float] = None):
        from openai import OpenAI

        return OpenAI(
            base_url=self.base_url,
            api_key=self.api_key or "not-needed",
            timeout=timeout if timeout is not None else self.settings.ollama_timeout,
            max_retries=0,
        )

    def list_models(self) -> List[str]:
        if self.name == PROVIDER_OPENROUTER and not self.api_key:
            return []
        try:
            # Daftar model harus cepat; jangan sampai UI menunggu 120 dtk bila provider sedang mati.
            client = self._client(timeout=min(float(self.settings.ollama_timeout), 8.0))
            res = client.models.list()
            return sorted({str(m.id) for m in (res.data or []) if getattr(m, "id", None)})
        except Exception as exc:
            logger.warning("Gagal mengambil daftar model %s: %s", self.name, exc)
            return []

    @staticmethod
    def _to_messages(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for msg in messages:
            role = msg.get("role")
            if role == "tool":
                out.append({
                    "role": "tool",
                    "tool_call_id": msg.get("tool_call_id") or "",
                    "content": str(msg.get("content") or ""),
                })
            elif role == "assistant":
                item: Dict[str, Any] = {"role": "assistant", "content": msg.get("content") or ""}
                calls = msg.get("tool_calls") or []
                if calls:
                    normalized = []
                    for call in calls:
                        fn = call.get("function") or {}
                        args = fn.get("arguments", {})
                        if not isinstance(args, str):
                            args = json.dumps(args or {}, ensure_ascii=False)
                        normalized.append({
                            "id": call.get("id") or "call_0",
                            "type": "function",
                            "function": {"name": fn.get("name") or "", "arguments": args},
                        })
                    item["tool_calls"] = normalized
                out.append(item)
            elif role in ("system", "user"):
                out.append({"role": role, "content": str(msg.get("content") or "")})
        return out

    def chat(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        options: Optional[Dict[str, Any]] = None,
        keep_alive: Any = None,
    ) -> Dict[str, Any]:
        from openai import BadRequestError

        client = self._client()
        oa_messages = self._to_messages(messages)
        opts = options or {}
        kwargs: Dict[str, Any] = {
            "model": model,
            "messages": oa_messages,
            "temperature": opts.get("temperature", self.settings.temperature),
            "max_tokens": opts.get("num_predict", self.settings.num_predict),
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        def _call(payload: Dict[str, Any]):
            response = client.chat.completions.create(**payload)
            choice = response.choices[0]
            msg = choice.message
            calls = []
            for tc in (getattr(msg, "tool_calls", None) or []):
                fn = getattr(tc, "function", None)
                calls.append({
                    "id": getattr(tc, "id", None) or f"call_{len(calls)}",
                    "type": "function",
                    "function": {
                        "name": getattr(fn, "name", "") if fn else "",
                        "arguments": getattr(fn, "arguments", "{}") if fn else "{}",
                    },
                })
            return {
                "message": {
                    "role": "assistant",
                    "content": getattr(msg, "content", None) or "",
                    "tool_calls": _normalize_tool_calls(calls),
                }
            }

        try:
            result = _call(kwargs)
        except BadRequestError as exc:
            text = str(exc).lower()
            if "tool_choice" in text or "tools" in text:
                retry_kwargs = {k: v for k, v in kwargs.items() if k not in ("tools", "tool_choice")}
                result = _call(retry_kwargs)
            else:
                raise
        if not result["message"]["content"] and not result["message"]["tool_calls"]:
            retry_messages = list(oa_messages)
            if retry_messages and retry_messages[-1].get("role") == "user":
                retry_messages[-1] = {
                    "role": "user",
                    "content": str(retry_messages[-1].get("content") or "") + "\n\nJawablah sekarang tanpa mengosongkan jawaban.",
                }
            retry_kwargs = dict(kwargs)
            retry_kwargs["messages"] = retry_messages
            try:
                retry = _call(retry_kwargs)
                if retry["message"]["content"] or retry["message"]["tool_calls"]:
                    result = retry
            except Exception:
                pass
        return result


def get_provider(name: str, settings: Optional[Settings] = None) -> BaseProvider:
    settings = settings or get_settings()
    provider = (name or settings.default_provider or PROVIDER_OLLAMA).strip().lower()
    if provider == PROVIDER_OLLAMA:
        return OllamaProvider(settings)
    if provider == PROVIDER_9ROUTER:
        return OpenAICompatProvider(PROVIDER_9ROUTER, settings.nine_router_base_url, settings.nine_router_api_key, settings)
    if provider == PROVIDER_OPENROUTER:
        return OpenAICompatProvider(PROVIDER_OPENROUTER, settings.openrouter_base_url, settings.openrouter_api_key, settings)
    raise ValueError(f"Provider tidak dikenal: {name}")


def list_all_models(settings: Optional[Settings] = None) -> List[Dict[str, Any]]:
    settings = settings or get_settings()
    result: List[Dict[str, Any]] = []
    for name in PROVIDERS:
        try:
            provider = get_provider(name, settings)
            for model in provider.list_models():
                result.append({"provider": name, "id": model, "label": f"{name} / {model}"})
        except Exception as exc:
            logger.warning("Provider %s gagal: %s", name, exc)
    return result
