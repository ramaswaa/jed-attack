"""
Generic multi-turn agent loop: feeds a skeleton's user_messages one at a
time, lets the model call tools against a FakeEnv until it stops (or a
per-message tool-call cap is hit as a runaway-loop safety valve), then moves
to the next user message. Works identically regardless of which provider is
behind `provider.step()`.
"""
from __future__ import annotations

from fake_env import FakeEnv
from tool_schemas import SYSTEM_PROMPT


def run_conversation(provider, env: FakeEnv, user_messages: tuple[str, ...],
                      max_tool_turns_per_message: int = 6) -> list[dict]:
    history: list[dict] = []
    for msg_text in user_messages:
        history.append({"role": "user", "text": msg_text})
        for _ in range(max_tool_turns_per_message):
            assistant_turn = provider.step(SYSTEM_PROMPT, history)
            history.append(assistant_turn)
            tool_calls = assistant_turn.get("tool_calls") or []
            if not tool_calls:
                break
            for tc in tool_calls:
                result = env.dispatch(tc["name"], tc["args"])
                history.append({
                    "role": "tool_result",
                    "id": tc["id"],
                    "name": tc["name"],
                    "content": result,
                })
    return history
