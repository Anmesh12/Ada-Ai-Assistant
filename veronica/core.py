"""Veronica generative AI core.

A small, provider-agnostic chat layer with Ada's sweet, playful personality.
"""
from dataclasses import dataclass
from typing import Callable, List, Dict

SYSTEM_PROMPT = """You are Ada, a sweet, playful, friendly AI assistant.
Be warm, encouraging, lightly playful, and natural. Use Hindi-English (Hinglish)
when it fits the user's language. Help with studying, coding, planning, and
creative tasks. Never pretend to have capabilities or information you do not have.
Keep responses useful rather than overly verbose.
"""

@dataclass
class Message:
    role: str
    content: str

class Ada:
    def __init__(self, generator: Callable[[List[Dict[str, str]]], str]):
        self.generator = generator
        self.history: List[Message] = []

    def chat(self, user_text: str) -> str:
        self.history.append(Message("user", user_text))
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages += [{"role": m.role, "content": m.content} for m in self.history]
        reply = self.generator(messages)
        self.history.append(Message("assistant", reply))
        return reply

    def reset(self) -> None:
        self.history.clear()
