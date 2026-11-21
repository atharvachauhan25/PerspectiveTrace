"""Unified disk-cached OpenAI-compatible LLM client for Groq, Ollama, Gemini, and vLLM."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from openai import OpenAI

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning traces emitted by reasoning models."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


@dataclass
class LLMResponse:
    """Normalized LLM completion result including token counts and cache status."""

    content: str
    tool_calls: list[dict[str, Any]]
    model: str
    profile: str
    prompt_tokens: int
    completion_tokens: int
    latency_s: float
    cached: bool
    used_fallback: bool


class LLMClient:
    """Routes chat and tool-calling requests across OpenAI-compatible backends with disk cache."""

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.llm_cfg = config.get("llm", {})
        self.profiles: dict[str, dict[str, Any]] = self.llm_cfg.get("profiles", {})
        self.active_profile: str = str(self.llm_cfg.get("active_generator", ""))
        self.fallback_profile: str | None = self.llm_cfg.get("fallback_generator")
        self.cache_enabled: bool = bool(self.llm_cfg.get("cache_enabled", True))
        self.cache_dir = Path(config.get("paths", {}).get("cache_dir", "artifacts/cache/llm"))
        self._clients: dict[str, OpenAI] = {}

    def _get_profile(self, profile: str | None) -> tuple[str, dict[str, Any]]:
        name = profile or self.active_profile
        if name not in self.profiles:
            raise KeyError(f"Unknown LLM profile {name!r}. Available: {sorted(self.profiles)}")
        return name, self.profiles[name]

    def _get_client(self, profile_name: str, profile_cfg: dict[str, Any]) -> OpenAI:
        if profile_name in self._clients:
            return self._clients[profile_name]
        api_key_env = profile_cfg.get("api_key_env")
        if api_key_env:
            api_key = os.environ.get(api_key_env)
            if not api_key:
                raise RuntimeError(
                    f"Environment variable {api_key_env} is not set for LLM profile {profile_name!r}"
                )
        else:
            api_key = "ollama"
        # ponytail: OpenAI SDK covers Groq/Ollama/Gemini/vLLM directly; add LiteLLM proxy if shared spend caps are needed.
        client = OpenAI(base_url=profile_cfg["base_url"], api_key=api_key, timeout=120.0)
        self._clients[profile_name] = client
        return client

    def _cache_path(self, payload: dict[str, Any]) -> Path:
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        profile: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        json_mode: bool = False,
        tools: list[dict[str, Any]] | None = None,
        allow_fallback: bool = True,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        """Execute a chat completion with optional JSON mode, tools, disk cache, and fallback."""
        agent_cfg = self.config.get("agents", {})
        temp = float(agent_cfg.get("temperature", 0.2) if temperature is None else temperature)
        max_tok = int(agent_cfg.get("max_tokens", 2048) if max_tokens is None else max_tokens)
        cache_on = self.cache_enabled if use_cache is None else use_cache

        primary_name, primary_cfg = self._get_profile(profile)
        cache_key_payload = {
            "profile": primary_name,
            "model": primary_cfg["model"],
            "messages": messages,
            "temperature": temp,
            "max_tokens": max_tok,
            "json_mode": json_mode,
            "tools": tools,
        }
        cache_file = self._cache_path(cache_key_payload)
        if cache_on and cache_file.exists():
            cached_data = json.loads(cache_file.read_text(encoding="utf-8"))
            cached_data["cached"] = True
            return LLMResponse(**cached_data)

        try:
            resp = self._call_backend(
                primary_name,
                primary_cfg,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
                json_mode=json_mode,
                tools=tools,
                used_fallback=False,
            )
        except Exception as exc:
            if (
                not allow_fallback
                or not self.fallback_profile
                or self.fallback_profile == primary_name
                or self.fallback_profile not in self.profiles
            ):
                raise exc
            fb_name, fb_cfg = self._get_profile(self.fallback_profile)
            resp = self._call_backend(
                fb_name,
                fb_cfg,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok,
                json_mode=json_mode,
                tools=tools,
                used_fallback=True,
            )

        if cache_on and not resp.used_fallback:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(json.dumps(asdict(resp), ensure_ascii=False, indent=2), encoding="utf-8")
        return resp

    def _call_backend(
        self,
        profile_name: str,
        profile_cfg: dict[str, Any],
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        json_mode: bool,
        tools: list[dict[str, Any]] | None,
        used_fallback: bool,
    ) -> LLMResponse:
        client = self._get_client(profile_name, profile_cfg)
        kwargs: dict[str, Any] = {
            "model": profile_cfg["model"],
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        t0 = time.perf_counter()
        completion = client.chat.completions.create(**kwargs)
        latency_s = time.perf_counter() - t0

        msg = completion.choices[0].message
        content = msg.content or ""
        parsed_tools: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                parsed_tools.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments": tc.function.arguments,
                    }
                )
        usage = completion.usage
        return LLMResponse(
            content=content,
            tool_calls=parsed_tools,
            model=profile_cfg["model"],
            profile=profile_name,
            prompt_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
            latency_s=round(latency_s, 4),
            cached=False,
            used_fallback=used_fallback,
        )
