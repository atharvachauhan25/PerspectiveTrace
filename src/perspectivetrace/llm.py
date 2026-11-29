"""Unified disk-cached OpenAI-compatible LLM client for Groq, Ollama, Gemini, and vLLM."""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import httpx
from openai import OpenAI

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def strip_think_tags(text: str) -> str:
    """Remove <think>...</think> reasoning traces emitted by reasoning models."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    return cleaned.strip()


def _resolve_api_key(api_key_env: str) -> str | None:
    """Resolve an API key from process env first, falling back to ~/.hermes/.env."""
    val = os.environ.get(api_key_env)
    if val:
        return val
    hermes_env = Path.home() / ".hermes" / ".env"
    if hermes_env.exists():
        for raw_line in hermes_env.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == api_key_env:
                cleaned = v.strip().strip('"').strip("'")
                if cleaned:
                    return cleaned
    return None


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

    def __init__(
        self,
        config: dict[str, Any],
        *,
        allow_fallback_default: bool = True,
        max_rate_limit_retries: int = 6,
    ) -> None:
        self.config = config
        self.llm_cfg = config.get("llm", {})
        self.profiles: dict[str, dict[str, Any]] = self.llm_cfg.get("profiles", {})
        self.active_profile: str = str(self.llm_cfg.get("active_generator", ""))
        self.fallback_profile: str | None = self.llm_cfg.get("fallback_generator")
        self.cache_enabled: bool = bool(self.llm_cfg.get("cache_enabled", True))
        self.allow_fallback_default: bool = allow_fallback_default
        self.max_rate_limit_retries: int = max_rate_limit_retries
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
            api_key = _resolve_api_key(str(api_key_env))
            if not api_key:
                raise RuntimeError(
                    f"Environment variable {api_key_env} is not set for LLM profile {profile_name!r}"
                )
        else:
            api_key = "ollama"
        # ponytail: OpenAI SDK covers Groq/Ollama/Gemini/vLLM directly; add LiteLLM proxy if shared spend caps are needed.
        client = OpenAI(base_url=profile_cfg["base_url"], api_key=api_key, timeout=60.0, max_retries=0)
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
        allow_fallback: bool | None = None,
        use_cache: bool | None = None,
    ) -> LLMResponse:
        """Execute a chat completion with optional JSON mode, tools, disk cache, and fallback."""
        agent_cfg = self.config.get("agents", {})
        primary_name, primary_cfg = self._get_profile(profile)
        temp = float(agent_cfg.get("temperature", 0.2) if temperature is None else temperature)
        default_max_tok = primary_cfg.get("max_tokens", agent_cfg.get("max_tokens", 2048))
        max_tok = int(default_max_tok if max_tokens is None else max_tokens)
        cache_on = self.cache_enabled if use_cache is None else use_cache
        fallback_on = self.allow_fallback_default if allow_fallback is None else allow_fallback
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
                not fallback_on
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

    def _call_anthropic_messages(
        self,
        profile_name: str,
        profile_cfg: dict[str, Any],
        *,
        messages: list[dict[str, Any]],
        temperature: float,
        max_tokens: int,
        used_fallback: bool,
    ) -> LLMResponse:
        api_key_env = profile_cfg.get("api_key_env")
        api_key = _resolve_api_key(str(api_key_env)) if api_key_env else None
        if api_key_env and not api_key:
            raise RuntimeError(
                f"Environment variable {api_key_env} is not set for LLM profile {profile_name!r}"
            )

        sys_parts: list[str] = []
        non_sys_msgs: list[dict[str, str]] = []
        for m in messages:
            role = str(m.get("role", "user"))
            content = str(m.get("content", ""))
            if role == "system":
                if content.strip():
                    sys_parts.append(content)
            else:
                non_sys_msgs.append({"role": role, "content": content})

        payload: dict[str, Any] = {
            "model": profile_cfg["model"],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": non_sys_msgs,
        }
        if sys_parts:
            payload["system"] = "\n\n".join(sys_parts)

        headers = {
            "x-api-key": api_key or "",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
            "user-agent": "anthropic-python/0.40",
        }
        body: dict[str, Any] | None = None
        latency_s = 0.0
        for retry in range(self.max_rate_limit_retries + 1):
            t0 = time.perf_counter()
            try:
                resp = httpx.post(profile_cfg["base_url"], json=payload, headers=headers, timeout=90.0)
                latency_s = time.perf_counter() - t0
                if resp.status_code in {429, 500, 502, 503, 504}:
                    if retry >= self.max_rate_limit_retries:
                        raise RuntimeError(
                            f"HTTP {resp.status_code} from {profile_name}: {resp.text[:300]}"
                        )
                    wait_s = min(30.0, 5.0 * (retry + 1))
                    print(
                        f"[llm retry {retry + 1}/{self.max_rate_limit_retries}] {profile_name} "
                        f"status={resp.status_code} wait={wait_s:.1f}s",
                        file=sys.stderr,
                        flush=True,
                    )
                    time.sleep(wait_s)
                    continue
                if resp.status_code >= 400:
                    raise RuntimeError(f"HTTP {resp.status_code} from {profile_name}: {resp.text[:300]}")
                body = resp.json()
                break
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                if retry >= self.max_rate_limit_retries:
                    raise
                wait_s = min(30.0, 5.0 * (retry + 1))
                print(
                    f"[llm retry {retry + 1}/{self.max_rate_limit_retries}] {profile_name} "
                    f"net={type(exc).__name__} wait={wait_s:.1f}s: {str(exc)[:100]}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)

        assert body is not None
        text_blocks = [
            str(b.get("text", ""))
            for b in (body.get("content") or [])
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        usage = body.get("usage") or {}
        return LLMResponse(
            content="".join(text_blocks),
            tool_calls=[],
            model=str(profile_cfg["model"]),
            profile=profile_name,
            prompt_tokens=int(usage.get("input_tokens") or 0),
            completion_tokens=int(usage.get("output_tokens") or 0),
            latency_s=round(latency_s, 4),
            cached=False,
            used_fallback=used_fallback,
        )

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
        if profile_cfg.get("provider") == "anthropic_messages":
            return self._call_anthropic_messages(
                profile_name,
                profile_cfg,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                used_fallback=used_fallback,
            )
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

        completion = None
        latency_s = 0.0
        for retry in range(self.max_rate_limit_retries + 1):
            t0 = time.perf_counter()
            try:
                completion = client.chat.completions.create(**kwargs)
                latency_s = time.perf_counter() - t0
                break
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                err_txt = str(exc).lower()
                if (
                    status_code == 400
                    and ("failed to validate json" in err_txt or "failed to generate json" in err_txt)
                    and "response_format" in kwargs
                ):
                    kwargs.pop("response_format", None)
                    continue
                resp_obj = getattr(exc, "response", None)
                headers = getattr(resp_obj, "headers", {}) if resp_obj is not None else {}
                is_hard_limit = (
                    "request too large" in err_txt
                    or "tokens per day" in err_txt
                    or str(headers.get("x-should-retry", "")).lower() == "false"
                )
                is_transient = (not is_hard_limit) and (
                    status_code in {429, 500, 502, 503, 504}
                    or "rate_limit" in err_txt
                    or "connection error" in err_txt
                    or "timed out" in err_txt
                )
                if not is_transient or retry >= self.max_rate_limit_retries:
                    raise
                retry_after = None
                ra = headers.get("retry-after")
                if ra:
                    try:
                        retry_after = float(ra)
                    except ValueError:
                        retry_after = None
                wait_s = (
                    min(65.0, retry_after + 1.0)
                    if retry_after is not None
                    else min(62.0, 10.0 * (retry + 1))
                )
                print(
                    f"[llm retry {retry + 1}/{self.max_rate_limit_retries}] {profile_name} "
                    f"status={status_code} wait={wait_s:.1f}s: {str(exc)[:140]}",
                    file=sys.stderr,
                    flush=True,
                )
                time.sleep(wait_s)
        assert completion is not None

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
