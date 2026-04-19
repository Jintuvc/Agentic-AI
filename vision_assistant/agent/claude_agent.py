"""Groq-based agent with tool-use loop. Fast, free cloud inference."""

from __future__ import annotations
import json
import queue
import threading
from typing import TYPE_CHECKING

from groq import Groq

from agent.tools import TOOL_DEFINITIONS, dispatch
from config import GROQ_API_KEY, GROQ_MODEL

if TYPE_CHECKING:
    from core.shared_state import SharedState
    from memory.object_history import ObjectHistory


SYSTEM_PROMPT = (
    "You are a real-time intelligent vision assistant with depth sensing. "
    "Rules: "
    "1. For 'where is X', 'how far is X', or 'distance to X', call find_object(query='X'). "
    "   The result has 'estimated_distance' (e.g. '~5.9 m') AND 'proximity' (e.g. 'Medium'). "
    "   ALWAYS say the estimated_distance value in your answer. Example: 'Your bed is ~5.9 m away.' "
    "   NEVER just say 'Medium' or 'Close' — always include the actual meter/km value. "
    "2. For general scene questions, call get_current_scene. "
    "   Each object has estimated_distance — mention it when relevant. "
    "3. find_object handles synonyms — trust matched_as. "
    "4. Be concise — under 40 words, plain sentences, no markdown."
)


class GroqAgent:
    """Synchronous Groq agent with tool-use loop."""

    def __init__(self, state: "SharedState", history: "ObjectHistory"):
        self._state = state
        self._history = history
        self._client = Groq(api_key=GROQ_API_KEY)

    def run(self, query: str) -> str:
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user",   "content": query},
        ]

        # Convert tool definitions to Groq format (same as OpenAI)
        for _ in range(8):
            try:
                response = self._client.chat.completions.create(
                    model=GROQ_MODEL,
                    messages=messages,
                    tools=TOOL_DEFINITIONS,
                    tool_choice="auto",
                    max_tokens=512,
                )
            except Exception as e:
                # Groq occasionally rejects malformed tool calls from the model;
                # retry once without tools so the user still gets an answer.
                err_str = str(e)
                if "tool_use_failed" in err_str or "failed_generation" in err_str:
                    fallback = self._client.chat.completions.create(
                        model=GROQ_MODEL,
                        messages=messages,
                        max_tokens=512,
                    )
                    return (fallback.choices[0].message.content or "").strip() or "I could not generate a response."
                raise

            msg = response.choices[0].message

            # No tool calls → final answer
            if not msg.tool_calls:
                return (msg.content or "").strip() or "I could not generate a response."

            # Append assistant message
            messages.append(msg)

            # Execute each tool
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}") or {}
                except json.JSONDecodeError:
                    args = {}

                result = dispatch(name, args, self._state, self._history)
                messages.append({
                    "role":         "tool",
                    "tool_call_id": tc.id,
                    "content":      result,
                })

        return "I was unable to complete that request."


class AgentThread(threading.Thread):
    """Consumes query_queue, runs Groq agent, enqueues TTS responses."""

    def __init__(self, shared_state: "SharedState", history: "ObjectHistory"):
        super().__init__(name="AgentThread", daemon=True)
        self._state = shared_state
        self._agent = GroqAgent(shared_state, history)

    def run(self):
        print(f"[Agent] Using Groq model: {GROQ_MODEL}")
        print("[Agent] Ready.")

        while not self._state.shutdown_event.is_set():
            try:
                query = self._state.query_queue.get(timeout=0.5)
            except queue.Empty:
                continue

            print(f"[Agent] Processing: {query}")
            try:
                response = self._agent.run(query)
                print(f"[Agent] Response: {response}")
                self._state.tts_queue.put(response)
            except Exception as e:
                print(f"[Agent] Error: {e}")
                self._state.tts_queue.put("Sorry, I encountered an error.")

        print("[Agent] Thread stopped.")
