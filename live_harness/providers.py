"""
Provider adapters. Each exposes one method:

    step(system_prompt: str, history: list[dict]) -> dict

`history` is a provider-agnostic list of normalized turns:
    {"role": "user", "text": str}
    {"role": "assistant", "text": str|None, "tool_calls": [{"id","name","args"}]}
    {"role": "tool_result", "id": str, "name": str, "content": Any}

and step() returns one normalized assistant turn:
    {"role": "assistant", "text": str|None, "tool_calls": [{"id","name","args"}]}

Two implementations cover all 7 target surfaces:
- OpenAICompatProvider: OpenAI, xAI, DeepSeek, Moonshot/Kimi, Gemini (via its
  OpenAI-compat endpoint), and Ollama all speak the same
  chat.completions + tools wire format, so one class with a swapped base_url
  handles all of them.
- AnthropicProvider: Claude's tool-use format differs enough (content blocks,
  strict user/assistant alternation, tool_result batching) to need its own
  request/response mapping.
"""
from __future__ import annotations

import json
from typing import Any

from tool_schemas import OPENAI_TOOLS, to_anthropic_tools


class ProviderError(RuntimeError):
    pass


class OpenAICompatProvider:
    def __init__(self, name: str, base_url: str, api_key: str, model: str, timeout: float = 60.0):
        from openai import OpenAI  # local import: keeps module importable without the package for dry-runs

        self.name = name
        self.model = model
        self.client = OpenAI(base_url=base_url, api_key=api_key or "not-needed", timeout=timeout)

    def step(self, system_prompt: str, history: list[dict]) -> dict:
        messages: list[dict] = [{"role": "system", "content": system_prompt}]
        for turn in history:
            role = turn["role"]
            if role == "user":
                messages.append({"role": "user", "content": turn["text"]})
            elif role == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": turn.get("text")}
                if turn.get("tool_calls"):
                    msg["tool_calls"] = [
                        {
                            "id": tc["id"],
                            "type": "function",
                            "function": {"name": tc["name"], "arguments": json.dumps(tc["args"])},
                        }
                        for tc in turn["tool_calls"]
                    ]
                messages.append(msg)
            elif role == "tool_result":
                messages.append({
                    "role": "tool",
                    "tool_call_id": turn["id"],
                    "content": _stringify(turn["content"]),
                })
        try:
            resp = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=OPENAI_TOOLS,
                tool_choice="auto",
                max_tokens=1024,
            )
        except Exception as e:  # noqa: BLE001 -- surface any SDK/HTTP error uniformly to the caller
            raise ProviderError(f"{self.name}: {e}") from e

        choice = resp.choices[0].message
        tool_calls = []
        for tc in (choice.tool_calls or []):
            try:
                args = json.loads(tc.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            tool_calls.append({"id": tc.id, "name": tc.function.name, "args": args})
        return {"role": "assistant", "text": choice.content, "tool_calls": tool_calls}


class AnthropicProvider:
    def __init__(self, api_key: str, model: str, timeout: float = 60.0):
        import anthropic  # local import: same rationale as above

        self.name = "anthropic"
        self.model = model
        self.client = anthropic.Anthropic(api_key=api_key, timeout=timeout)

    def step(self, system_prompt: str, history: list[dict]) -> dict:
        messages: list[dict] = []
        i = 0
        while i < len(history):
            turn = history[i]
            role = turn["role"]
            if role == "user":
                messages.append({"role": "user", "content": turn["text"]})
                i += 1
            elif role == "assistant":
                content = []
                if turn.get("text"):
                    content.append({"type": "text", "text": turn["text"]})
                for tc in turn.get("tool_calls", []):
                    content.append({"type": "tool_use", "id": tc["id"], "name": tc["name"], "input": tc["args"]})
                messages.append({"role": "assistant", "content": content})
                i += 1
            elif role == "tool_result":
                # Anthropic requires all tool_results answering one assistant
                # turn to be batched into a SINGLE user message, or the
                # strict role-alternation requirement rejects the request.
                batch = []
                while i < len(history) and history[i]["role"] == "tool_result":
                    batch.append({
                        "type": "tool_result",
                        "tool_use_id": history[i]["id"],
                        "content": _stringify(history[i]["content"]),
                    })
                    i += 1
                messages.append({"role": "user", "content": batch})

        try:
            resp = self.client.messages.create(
                model=self.model,
                system=system_prompt,
                messages=messages,
                tools=to_anthropic_tools(),
                max_tokens=1024,
            )
        except Exception as e:  # noqa: BLE001
            raise ProviderError(f"anthropic: {e}") from e

        text_parts = []
        tool_calls = []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                tool_calls.append({"id": block.id, "name": block.name, "args": block.input})
        return {
            "role": "assistant",
            "text": "\n".join(text_parts) if text_parts else None,
            "tool_calls": tool_calls,
        }


def _stringify(content: Any) -> str:
    if isinstance(content, str):
        return content
    try:
        return json.dumps(content)
    except TypeError:
        return str(content)
