"""Handy-inspired local SQLite transcript history + searchable HTML & Markdown mirror."""

from __future__ import annotations

import html
import json
import sqlite3
from datetime import datetime
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "history.db"
MD_PATH = BASE_DIR / "transcripts.md"
HTML_PATH = BASE_DIR / "history.html"
AUDIO_DIR = BASE_DIR / "data" / "history_audio"


def init_db(db_path: Path = DB_PATH) -> None:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS transcripts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                text TEXT NOT NULL,
                duration_s REAL,
                transcribe_s REAL,
                gain_applied REAL,
                voiceprint_score REAL,
                audio_path TEXT,
                model TEXT
            )
            """
        )
        conn.commit()


def save_transcript(
    text: str,
    duration_s: float = 0.0,
    transcribe_s: float = 0.0,
    gain_applied: float = 1.0,
    voiceprint_score: float | None = None,
    audio_path: str | None = None,
    model: str = "",
    db_path: Path = DB_PATH,
) -> int:
    init_db(db_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with sqlite3.connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO transcripts
            (created_at, text, duration_s, transcribe_s, gain_applied, voiceprint_score, audio_path, model)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (now, text, duration_s, transcribe_s, gain_applied, voiceprint_score, audio_path, model),
        )
        conn.commit()
        row_id = int(cur.lastrowid)

    # Append to human-readable Markdown log
    score_str = f" | vp={voiceprint_score:.2f}" if voiceprint_score is not None else ""
    with MD_PATH.open("a", encoding="utf-8") as f:
        f.write(f"- **{now}** ({duration_s:.1f}s{score_str}): {text}\n")

    return row_id


def get_recent(limit: int = 15, db_path: Path = DB_PATH) -> list[dict]:
    init_db(db_path)
    with sqlite3.connect(db_path) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM transcripts ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(r) for r in rows]


def export_html(limit: int = 500, db_path: Path = DB_PATH, out_path: Path = HTML_PATH) -> Path:
    rows = get_recent(limit=limit, db_path=db_path)
    cards = []
    for r in rows:
        vp = f" · match {r['voiceprint_score']:.2f}" if r["voiceprint_score"] is not None else ""
        meta = f"{r['created_at']} · {r['duration_s'] or 0:.1f}s{vp}"
        escaped = html.escape(r["text"])
        js_text = json.dumps(r["text"])
        cards.append(
            f'<div class="card" data-text="{html.escape(r["text"].lower())}">'
            f'<div class="meta">{html.escape(meta)}'
            f'<button onclick=\'copyText({js_text}, this)\'>Copy</button></div>'
            f'<div class="txt">{escaped}</div></div>'
        )

    page = f"""<!doctype html>
<html><head><meta charset="utf-8"><title>Whisper Dictate — History</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, sans-serif; max-width: 780px; margin: 32px auto; padding: 0 16px; background: #111; color: #eee; }}
  h1 {{ font-size: 20px; margin-bottom: 12px; }}
  input {{ width: 100%; padding: 10px 12px; border-radius: 8px; border: 1px solid #333; background: #1c1c1e; color: #fff; font-size: 14px; margin-bottom: 16px; box-sizing: border-box; }}
  .card {{ background: #1c1c1e; border: 1px solid #2c2c2e; border-radius: 10px; padding: 12px 14px; margin-bottom: 10px; }}
  .meta {{ font-size: 12px; color: #8e8e93; display: flex; justify-content: space-between; align-items: center; margin-bottom: 6px; }}
  .txt {{ font-size: 15px; line-height: 1.45; white-space: pre-wrap; }}
  button {{ background: #2c2c2e; color: #fff; border: none; border-radius: 6px; padding: 4px 10px; cursor: pointer; font-size: 12px; }}
  button:hover {{ background: #3a3a3c; }}
</style></head>
<body>
  <h1>Whisper Dictate — Transcript History ({len(rows)})</h1>
  <input id="q" placeholder="Search transcripts..." oninput="filter()">
  <div id="list">{''.join(cards) if cards else '<p style="color:#888">No transcripts yet.</p>'}</div>
  <script>
    function copyText(t, btn) {{
      navigator.clipboard.writeText(t);
      const old = btn.textContent; btn.textContent = 'Copied!';
      setTimeout(() => btn.textContent = old, 1000);
    }}
    function filter() {{
      const q = document.getElementById('q').value.toLowerCase();
      document.querySelectorAll('.card').forEach(c => {{
        c.style.display = c.dataset.text.includes(q) ? '' : 'none';
      }});
    }}
  </script>
</body></html>"""
    out_path.write_text(page, encoding="utf-8")
    return out_path
