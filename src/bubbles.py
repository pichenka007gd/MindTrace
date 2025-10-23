#!/usr/bin/env python3
import os
import json
from datetime import datetime
from typing import List, Dict, Any
from src.trace import Batcher

def generate_bubbles(
    json_path: str = "test.json",
    out_folder: str = "chace",
    max_tokens: int = 128000,
    session_gap_seconds: int = 60*60*24
) -> List[Dict[str, Any]]:
    """
    Загружает JSON сообщений, строит пузыри событий, переименовывает участников в A, B, C...
    и сохраняет каждую группу сообщений в отдельный файл в out_folder.
    Возвращает список пузырей с текстом и маппингом участников.
    """
    os.makedirs(out_folder, exist_ok=True)

    # ====== загружаем JSON ======
    with open(json_path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    msgs = raw.get("messages") if isinstance(raw, dict) and raw.get("messages") else raw

    # ====== создаем батчер ======
    b = Batcher(msgs, max_tokens_per_batch=max_tokens)

    # ====== строим пузыри ======
    bubbles = b.build_event_bubbles(session_gap_seconds=session_gap_seconds)

    bubble_texts = []
    for i, bubble in enumerate(bubbles):
        participants = sorted({m["author"] for m in bubble})
        mapping = {p: chr(65 + idx) for idx, p in enumerate(participants)}  # A, B, C...
        start = min(m["__date__"] for m in bubble if m["__date__"])
        end = max(m["__date__"] for m in bubble if m["__date__"])
        start_str = start.strftime("%Y-%m-%d %H") if start else "unknown"
        end_str = end.strftime("%Y-%m-%d %H") if end else "unknown"

        lines = []
        for m in bubble:
            author_code = mapping.get(m["author"], "?")
            text = m.get("text", "").replace("\n"," ").strip()
            if not text:
                # обработка медиа
                raw = m.get("__raw__", {})
                media_type = m.get("type", "media")
                fname = raw.get("file_name") or raw.get("photo") or raw.get("file") or ""
                text = f"<{media_type}>"
            lines.append(f"{author_code}: {text}")

        header = f"Bubble {i+1} | Period: {start_str} - {end_str}"
        bubble_text = header + "\n" + "\n".join(lines)
        bubble_texts.append({"text": bubble_text, "mapping": mapping, "start": start_str, "end": end_str})

        # сохраняем для просмотра
        fname = os.path.join(out_folder, f"bubble_{i+1}.txt")
        with open(fname, "w", encoding="utf-8") as f:
            f.write(bubble_text)

    print(f"Сгенерировано {len(bubble_texts)} пузырей в папке '{out_folder}'.")
    return bubble_texts


# ====== если запуск как скрипт ======
if __name__ == "__main__":
    # можно изменить параметры здесь
    generate_bubbles()
