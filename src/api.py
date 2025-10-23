#!/usr/bin/env python3
import asyncio
import time
from dataclasses import dataclass
from typing import Optional, List, Dict, Any
import openai
from dotenv import load_dotenv
import os

load_dotenv(".env")

@dataclass
class Response:
    text: str
    deepthink_duration: Optional[float] = None
    deepthink_content: Optional[str] = None
    meta: Dict[str, Any] = None

class OpenAIClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        model: str = "deepseek-chat",
        chat_id: Optional[str] = None,
        verbose: bool = False,
    ):
        self.api_key = os.getenv("API_KEY") or api_key
        self.api_base = os.getenv("API_BASE") or api_base
        self.model = model
        self.verbose = verbose
        self.chat_id = chat_id or "default-chat"
        self._chats: Dict[str, List[Dict[str, Any]]] = {self.chat_id: []}
        self._last_response: Optional[Response] = None
        openai.api_key = self.api_key
        if self.api_base:
            openai.api_base = self.api_base
        self._initialized = True

    def _ensure_initialized(self):
        if not self._initialized:
            raise RuntimeError("Client not initialized.")

    async def send_message(
        self,
        text: str,
        deepthink: bool = True,
        search: bool = False,
        timeout: int = 60,
    ) -> Response:
        self._ensure_initialized()
        chat_id = self.chat_id
        self._chats.setdefault(chat_id, []).append({"role": "user", "text": text, "ts": time.time()})
        try:
            resp = await asyncio.to_thread(
                lambda: openai.ChatCompletion.create(
                    model=self.model,
                    messages=[{"role": m["role"], "content": m["text"]} for m in self._chats[chat_id]],
                    request_timeout=timeout
                )
            )
            content = resp.choices[0].message.content
        except Exception as e:
            content = f"[Error: {e}]"

        deepthink_duration = 0.0
        deepthink_content = None
        if deepthink:
            deepthink_duration = round(min(5.0, max(0.1, len(text)/40.0)), 2)
            deepthink_content = f"Mock deepthink analysis ({len(text)} chars)."

        response = Response(
            text=content,
            deepthink_duration=deepthink_duration,
            deepthink_content=deepthink_content,
            meta={"chat_id": chat_id}
        )

        self._chats[chat_id].append({"role": "assistant", "text": response.text, "ts": time.time()})
        self._last_response = response
        return response

    async def regenerate_response(self, timeout: int = 60) -> Response:
        self._ensure_initialized()
        if not self._last_response:
            raise RuntimeError("No previous response to regenerate")
        user_msg = self._chats[self.chat_id][-2]["text"]
        return await self.send_message(user_msg, timeout=timeout)

    async def reset_chat(self) -> None:
        self._ensure_initialized()
        self._chats[self.chat_id] = []
        self._last_response = None

    async def switch_chat(self, chat_id: str) -> None:
        self._ensure_initialized()
        self.chat_id = chat_id
        self._chats.setdefault(chat_id, [])

    def list_chats(self) -> List[str]:
        return list(self._chats.keys())

    def get_chat_history(self, chat_id: Optional[str] = None) -> List[Dict[str, Any]]:
        chat_id = chat_id or self.chat_id
        return list(self._chats.get(chat_id, []))


if __name__ == "__main__":
    async def demo():
        client = OpenAIClient()
        r = await client.send_message("Tell me 10 cow words")
        print("RESP:", r)
        r2 = await client.regenerate_response()
        print("REGEN:", r2)
        print("History:", client.get_chat_history())

    asyncio.run(demo())
