#!/usr/bin/env python3
import os
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime, timezone
from collections import Counter, defaultdict

try:
    import tiktoken
except Exception:
    tiktoken = None

import openai

def parse_date(m: Dict[str,Any]) -> Optional[datetime]:
    if "date_unixtime" in m and m["date_unixtime"]:
        try:
            ts = int(str(m["date_unixtime"]))
            return datetime.fromtimestamp(ts, tz=timezone.utc)
        except Exception:
            pass
    if "date" in m and m["date"]:
        try:
            # ISO format fallback
            return datetime.fromisoformat(m["date"])
        except Exception:
            try:
                # strip timezone Z
                s = m["date"].replace("Z", "+00:00")
                return datetime.fromisoformat(s)
            except Exception:
                return None
    return None

def est_tokens(text: str, model: str = "gpt-4") -> int:
    if tiktoken:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            try:
                enc = tiktoken.get_encoding("cl100k_base")
            except Exception:
                enc = None
        if enc:
            return len(enc.encode(text))
    # fallback heuristic: 4 chars ~ 1 token (common rough approx)
    return max(1, int(len(text) / 4))

class Batch:
    def __init__(self, items: List[Dict[str,Any]], token_est: int):
        self.items = items
        self.token_est = token_est
        self.start = None
        self.end = None
        self.participants = set()
        if items:
            dates = [it["__date__"] for it in items if it.get("__date__")]
            if dates:
                self.start = min(dates)
                self.end = max(dates)
        for it in items:
            if it.get("author"):
                self.participants.add(it["author"])

class Batcher:
    def __init__(
        self,
        messages: List[Dict[str,Any]],
        model: str = "deepseek-chat",
        max_tokens_per_batch: int = 128000,
        token_margin: int = 1024,
    ):
        self.raw = messages
        self.model = model
        self.max_tokens = max_tokens_per_batch
        self.token_margin = token_margin
        openai.api_key = os.getenv("API_KEY") or os.getenv("OPENAI_API_KEY")
        if os.getenv("API_BASE"):
            openai.api_base = os.getenv("API_BASE")

    def normalize_messages(self) -> List[Dict[str,Any]]:
        out = []
        for m in sorted(self.raw, key=lambda x: (parse_date(x) or datetime.min)):
            date = parse_date(m)
            text = m.get("text")
            if isinstance(text, list) or isinstance(text, dict):
                # stringify mixed text parts
                try:
                    parts = []
                    if isinstance(text, list):
                        for p in text:
                            if isinstance(p, str):
                                parts.append(p)
                            elif isinstance(p, dict):
                                parts.append(str(p.get("text","")))
                            else:
                                parts.append(str(p))
                    else:
                        parts.append(str(text.get("text","")))
                    text_s = "".join(parts)
                except Exception:
                    text_s = json.dumps(text, ensure_ascii=False)
            else:
                text_s = "" if text is None else str(text)
            author = m.get("from") or m.get("from_id") or "<unknown>"
            content_type = "text"
            if m.get("media_type"):
                content_type = m.get("media_type")
            else:
                for fld in ("file","photo","sticker","audio","video"):
                    if fld in m:
                        content_type = fld
                        break
            out.append({
                "author": author,
                "text": text_s,
                "type": content_type,
                "__raw__": m,
                "__date__": date
            })
        return out

    def sessionize(self, gap_seconds: int = 60*60*2) -> List[List[Dict[str,Any]]]:
        msgs = self.normalize_messages()
        sessions = []
        cur = []
        prev_date = None
        for m in msgs:
            d = m["__date__"]
            if prev_date is None:
                cur.append(m)
                prev_date = d
                continue
            gap = (d - prev_date).total_seconds() if (d and prev_date) else 0
            if gap > gap_seconds:
                if cur:
                    sessions.append(cur)
                cur = [m]
            else:
                cur.append(m)
            prev_date = d
        if cur:
            sessions.append(cur)
        return sessions

    def active_bursts(self, window_minutes: int = 60, min_msgs: int = 3) -> List[Tuple[datetime, datetime, List[Dict[str,Any]]]]:
        msgs = self.normalize_messages()
        out = []
        n = len(msgs)
        for i in range(n):
            start = msgs[i]["__date__"]
            if start is None:
                continue
            j = i
            while j < n and (msgs[j]["__date__"] - start).total_seconds() <= window_minutes*60:
                j += 1
            segment = msgs[i:j]
            if len(segment) >= min_msgs:
                out.append((segment[0]["__date__"], segment[-1]["__date__"], segment))
        return out

    def build_event_bubbles(self, session_gap_seconds: int = 60*60*2) -> List[List[Dict[str,Any]]]:
        sessions = self.sessionize(session_gap_seconds)
        # sessions are already event-like bubbles; can further split if session very long by active bursts
        bubbles = []
        for s in sessions:
            if len(s) <= 50:
                bubbles.append(s)
            else:
                # split large sessions into chunks of 50 messages
                for i in range(0, len(s), 50):
                    bubbles.append(s[i:i+50])
        return bubbles

    def format_item_line(self, item: Dict[str,Any]) -> str:
        d = item.get("__date__")
        timestr = d.isoformat() if d else ""
        author = item.get("author","<unknown>")
        text = item.get("text","")
        ttype = item.get("type","text")
        if text.strip() == "":
            # use placeholder for media-only messages
            raw = item.get("__raw__", {})
            fname = raw.get("file_name") or raw.get("photo") or raw.get("file") or ""
            desc = f" [{fname}]" if fname else ""
            return f"{timestr} | {author} | <{ttype}{desc}>"
        return f"{timestr} | {author} | {text}"

    def build_batches(self, max_tokens: Optional[int] = None) -> List[Batch]:
        if max_tokens is None:
            max_tokens = self.max_tokens
        bubbles = self.build_event_bubbles()
        batches: List[Batch] = []
        cur_items: List[Dict[str,Any]] = []
        cur_tokens = 0
        for b in bubbles:
            # format bubble text
            lines = [self.format_item_line(it) + "\n" for it in b]
            bubble_text = "".join(lines)
            bubble_tokens = est_tokens(bubble_text, model=self.model)
            if cur_tokens + bubble_tokens + self.token_margin > max_tokens:
                if cur_items:
                    batches.append(Batch(cur_items, cur_tokens))
                # if single bubble itself too big, split it by messages
                if bubble_tokens + self.token_margin > max_tokens:
                    # split by individual message lines
                    for it in b:
                        line = self.format_item_line(it) + "\n"
                        ltoks = est_tokens(line, model=self.model)
                        if cur_tokens + ltoks + self.token_margin > max_tokens:
                            if cur_items:
                                batches.append(Batch(cur_items, cur_tokens))
                            cur_items = [it]
                            cur_tokens = ltoks
                        else:
                            cur_items.append(it)
                            cur_tokens += ltoks
                else:
                    cur_items = b.copy()
                    cur_tokens = bubble_tokens
            else:
                cur_items.extend(b)
                cur_tokens += bubble_tokens
        if cur_items:
            batches.append(Batch(cur_items, cur_tokens))
        # attach dates/participants inside batches
        for batch in batches:
            dates = [it["__date__"] for it in batch.items if it.get("__date__")]
            if dates:
                batch.start = min(dates)
                batch.end = max(dates)
            batch.participants = set(it["author"] for it in batch.items if it.get("author"))
        return batches

    def batch_to_text(self, batch: Batch, header: Optional[str] = None) -> str:
        lines = [self.format_item_line(it) for it in batch.items]
        meta = []
        if batch.start and batch.end:
            meta.append(f"period: {batch.start.isoformat()} - {batch.end.isoformat()}")
        if batch.participants:
            meta.append("participants: " + ", ".join(sorted(batch.participants)))
        meta_s = " | ".join(meta)
        header_line = (header + "\n\n") if header else ""
        return header_line + meta_s + "\n\n" + "\n".join(lines)

    def summarize_batch(self, batch: Batch, summary_max_tokens: int = 1024, role_instructions: Optional[str] = None) -> Dict[str,Any]:
        text = self.batch_to_text(batch)
        system = (
            "Ты — профессиональный психолог. По предоставленным сообщениям дай краткую выжимку: "
            "1) Что произошло (несколько предложений). 2) Какие ключевые темы/события. 3) Краткий эмоциональный профиль участников. "
            "4) Отношения между участниками (кто активен/доминирует/пассивен). 5) Укажи даты/временные окна. "
            "Отдавай результат в JSON с полями: summary, events, emotions, relationships, period, participants."
        )
        if role_instructions:
            system = role_instructions
        messages = [
            {"role":"system","content":system},
            {"role":"user","content":text}
        ]
        try:
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                max_tokens=summary_max_tokens,
                temperature=0.1
            )
            content = resp.choices[0].message.content
            return {"ok": True, "content": content}
        except Exception as e:
            # fallback: produce a tiny heuristic summary
            participants = list(batch.participants) if batch.participants else []
            cnt = Counter(it["author"] for it in batch.items)
            top = cnt.most_common(3)
            simple = {
                "summary": f"От {len(batch.items)} сообщений между {', '.join(participants)}.",
                "events": [],
                "emotions": {},
                "relationships": {p: ("active" if cnt[p] > 5 else "normal") for p in participants},
                "period": f"{batch.start} - {batch.end}",
                "participants": participants,
                "note": f"LLM call failed: {e}"
            }
            return {"ok": False, "content": json.dumps(simple, default=str, ensure_ascii=False)}

    def combine_summaries(self, summaries: List[str], combined_max_tokens: int = 2048) -> Dict[str,Any]:
        system = (
            "Ты — эксперт-психолог. На основании списка кратких выжимок событий (каждая — отдельная строка или абзац) "
            "Собери общий психологический портрет участников: характерные черты, модели взаимодействия, розвитие отношений, риски и рекомендации. "
            "Верни JSON с ключами: portraits (map username -> text), relations (text), timeline (короткая хронология), overall_summary (text)."
        )
        joined = "\n\n".join(summaries)
        messages = [
            {"role":"system","content":system},
            {"role":"user","content":joined}
        ]
        try:
            resp = openai.ChatCompletion.create(
                model=self.model,
                messages=messages,
                max_tokens=combined_max_tokens,
                temperature=0.1
            )
            return {"ok": True, "content": resp.choices[0].message.content}
        except Exception as e:
            return {"ok": False, "content": f"LLM combine failed: {e}"}

if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Использование: python batcher.py <chat.json>")
        raise SystemExit(1)
    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        raw = json.load(f)
    # ожидаем структуру: {"messages": [...]}
    msgs = raw.get("messages") if isinstance(raw, dict) and raw.get("messages") else raw
    b = Batcher(msgs, model=os.getenv("MODEL") or "deepseek-chat")
    batches = b.build_batches()
    print(f"Собрано {len(batches)} батчей.")
    summaries = []
    for i, batch in enumerate(batches):
        print("Batch", i, "msgs:", len(batch.items), "tokens_est:", batch.token_est)
        res = b.summarize_batch(batch, summary_max_tokens=512)
        if res.get("ok"):
            print("LLM summary OK")
            summaries.append(res["content"])
        else:
            print("Fallback summary:", res["content"])
            summaries.append(res["content"])
    combined = b.combine_summaries(summaries, combined_max_tokens=1024)
    print("Combined result:")
    print(combined["content"])
