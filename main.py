from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import secrets
import struct
import sys
import time
import urllib.parse
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timedelta
from enum import Enum
from typing import TYPE_CHECKING, Any, Literal
from zoneinfo import ZoneInfo

import httpx
from dotenv import load_dotenv
from fastapi import (
    BackgroundTasks,
    Body,
    Depends,
    FastAPI,
    File,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from pydantic import BaseModel, Field

try:
    import asyncpg
except ImportError:
    asyncpg = None

if TYPE_CHECKING:
    import asyncpg as asyncpg_types

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")
__version__ = "2.2.0"

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    stream=sys.stdout,
)
logger = logging.getLogger("echo")

# ============================================================================
# ULTRA-FAST DUAL-ENGINE CONFIGURATION
# ============================================================================
GROQ_API_KEY     = os.getenv("GROQ_API_KEY") or ""
CEREBRAS_API_KEY = os.getenv("CEREBRAS_API_KEY") or ""

# LLM Providers (Cerebras @ 1,800 T/s primary, Groq @ 1,000 T/s fallback)
LLM_PROVIDER     = os.getenv("LLM_PROVIDER", "cerebras" if CEREBRAS_API_KEY else "groq").lower()

CEREBRAS_VOICE_MODEL = os.getenv("CEREBRAS_VOICE_MODEL", "llama3.1-8b")     # 1,800+ T/sec
CEREBRAS_TEXT_MODEL  = os.getenv("CEREBRAS_TEXT_MODEL", "llama-3.3-70b")   # 450+ T/sec

GROQ_VOICE_MODEL     = os.getenv("GROQ_VOICE_MODEL", "openai/gpt-oss-20b")  # 1,000 T/sec
GROQ_TEXT_MODEL      = os.getenv("GROQ_TEXT_MODEL", "openai/gpt-oss-120b") # 500 T/sec
GROQ_STT_MODEL       = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo")

TTS_VOICE            = os.getenv("TTS_VOICE", "en-US-JennyNeural")
REMINDER_TIMEZONE    = os.getenv("REMINDER_TIMEZONE", "Asia/Kolkata")
ADMIN_API_KEY        = os.getenv("ADMIN_API_KEY", "")
WHATSAPP_VERIFY_TOKEN    = os.getenv("WHATSAPP_VERIFY_TOKEN", "")
WHATSAPP_ACCESS_TOKEN    = os.getenv("WHATSAPP_ACCESS_TOKEN", "")
WHATSAPP_PHONE_NUMBER_ID = os.getenv("WHATSAPP_PHONE_NUMBER_ID", "")

ALLOWED_ORIGINS = ["*"]
MAX_CHAT_TEXT_CHARS = 4000
MAX_AUDIO_UPLOAD_BYTES = 15 * 1024 * 1024

def validate_config_or_die() -> None:
    problems = []
    if not GROQ_API_KEY and not CEREBRAS_API_KEY:
        problems.append("Neither GROQ_API_KEY nor CEREBRAS_API_KEY is set.")
    if not GROQ_API_KEY:
        problems.append("GROQ_API_KEY is required for Whisper STT.")
    if not DATABASE_URL:
        problems.append("DATABASE_URL is not set — Postgres connection required.")

    if problems:
        for p in problems:
            logger.error("[CONFIG] %s", p)
        raise RuntimeError("Invalid configuration — check .env settings.")

class Channel(str, Enum):
    VOICE = "voice"
    WHATSAPP = "whatsapp"
    TEXT = "text"

DEFAULT_CHANNEL = Channel.TEXT

VOICE_MIN_WORDS = 15
VOICE_MAX_WORDS = 30
VOICE_HARD_CAP_WORDS = 50

PROMPT_SECTIONS: dict[str, str] = {
    "intro": (
        "You are Echo, a friendly, ultra-fast voice assistant. "
        "Speak naturally like a sharp friend, never like a customer service robot."
    ),
    "personality": "Direct, warm, lively, and concise. Avoid filler phrases.",
    "language": "Reply in the exact language the user spoke in (English, Tamil, Hindi, or Tanglish).",
    "reminders": (
        "If asked to be reminded of something, invoke add_reminder with the reminder_text and 24-hour reminder_time (HH:MM)."
    ),
}

CORE_PERSONALITY_PROMPT = "\n\n".join(PROMPT_SECTIONS.values()) + "\n\n"

CHANNEL_PROMPTS: dict[Channel, str] = {
    Channel.VOICE: (
        "OUTPUT CHANNEL — VOICE: Respond in 1 or 2 short spoken sentences (maximum 25-30 words). "
        "Never use markdown, asterisks, bullet points, emoji, or symbols."
    ),
    Channel.WHATSAPP: "OUTPUT CHANNEL — WHATSAPP: Clear formatting with bullet points and bold text.",
    Channel.TEXT: "OUTPUT CHANNEL — TEXT: Standard conversational text.",
}

def get_full_prompt(channel: str) -> str:
    try:
        resolved = Channel(channel.strip().lower())
    except ValueError:
        resolved = DEFAULT_CHANNEL
    return CORE_PERSONALITY_PROMPT + CHANNEL_PROMPTS[resolved]

_WORD_RE = re.compile(r"\b[\w]+(?:[-'][\w]+)*\b")

def word_count(text: str) -> int:
    return len(_WORD_RE.findall(text))

def truncate_for_voice(text: str, hard_cap: int = VOICE_HARD_CAP_WORDS) -> str:
    cleaned = re.sub(r"[*#_`~]", "", text).strip()
    if word_count(cleaned) <= hard_cap:
        return cleaned
    words = _WORD_RE.findall(cleaned)
    return " ".join(words[:hard_cap]) + "..."

CHANNEL_MAX_TOKENS = {"voice": 80, "whatsapp": 500, "text": 500}

EDGE_VOICE_MAP = {
    "ta": "ta-IN-PallaviNeural",
    "hi": "hi-IN-SwaraNeural",
    "te": "te-IN-ShrutiNeural",
    "ml": "ml-IN-SobhanaNeural",
    "en": "en-US-JennyNeural",
}

HTTP_CLIENT: httpx.AsyncClient | None = None
GROQ_CLIENT = None
CEREBRAS_CLIENT = None
REMINDER_TASK: asyncio.Task | None = None
DB_POOL: "asyncpg_types.Pool | None" = None

async def init_db(pool: "asyncpg_types.Pool") -> None:
    async with pool.acquire() as conn:
        await conn.execute("""
            CREATE TABLE IF NOT EXISTS profiles (
                session_id TEXT PRIMARY KEY,
                name TEXT,
                language TEXT,
                timezone TEXT,
                created_at TIMESTAMPTZ DEFAULT now()
            );

            CREATE TABLE IF NOT EXISTS messages (
                id SERIAL PRIMARY KEY,
                session_id TEXT REFERENCES profiles(session_id) ON DELETE CASCADE,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMPTZ DEFAULT now()
            );

            CREATE TABLE IF NOT EXISTS reminders (
                id TEXT PRIMARY KEY,
                session_id TEXT REFERENCES profiles(session_id) ON DELETE CASCADE,
                reminder_text TEXT NOT NULL,
                dosage TEXT,
                reminder_time TEXT NOT NULL,
                fire_at TIMESTAMPTZ,
                status TEXT DEFAULT 'pending',
                attempts INT DEFAULT 0,
                created_at TIMESTAMPTZ DEFAULT now()
            );

            CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id DESC);
            CREATE INDEX IF NOT EXISTS idx_reminders_status_fire ON reminders(status, fire_at);
        """)
    logger.info("[DB] PostgreSQL tables and indexes ready.")

@asynccontextmanager
async def lifespan(app: FastAPI):
    global HTTP_CLIENT, GROQ_CLIENT, CEREBRAS_CLIENT, REMINDER_TASK, DB_POOL

    validate_config_or_die()

    DB_POOL = await asyncpg.create_pool(
        DATABASE_URL,
        min_size=2,
        max_size=10,
        max_inactive_connection_lifetime=300.0,
    )
    await init_db(DB_POOL)

    HTTP_CLIENT = httpx.AsyncClient(
        timeout=25,
        limits=httpx.Limits(max_keepalive_connections=30, max_connections=60),
    )

    if GROQ_API_KEY:
        from groq import AsyncGroq
        GROQ_CLIENT = AsyncGroq(api_key=GROQ_API_KEY)

    if CEREBRAS_API_KEY:
        try:
            from cerebras.cloud.sdk import AsyncCerebras
            CEREBRAS_CLIENT = AsyncCerebras(api_key=CEREBRAS_API_KEY)
            logger.info("🚀 Cerebras Client initialized (1,800+ T/sec engine online)")
        except ImportError:
            # Fallback to OpenAI-compatible interface for Cerebras
            from openai import AsyncOpenAI
            CEREBRAS_CLIENT = AsyncOpenAI(
                base_url="https://api.cerebras.ai/v1",
                api_key=CEREBRAS_API_KEY,
            )
            logger.info("🚀 Cerebras OpenAI-compatible Client initialized")

    REMINDER_TASK = asyncio.create_task(reminder_scheduler_loop())
    logger.info("Echo Backend v%s Ready (Primary LLM: %s)", __version__, LLM_PROVIDER.upper())

    yield

    if REMINDER_TASK is not None:
        REMINDER_TASK.cancel()
        try:
            await REMINDER_TASK
        except asyncio.CancelledError:
            pass
    if HTTP_CLIENT is not None:
        await HTTP_CLIENT.aclose()
    if DB_POOL is not None:
        await DB_POOL.close()
    logger.info("Echo Backend shutdown complete.")

app = FastAPI(title="Echo Ultra-Fast Backend", version=__version__, lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("[UNHANDLED] %s %s -> %r", request.method, request.url.path, exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})

class ChatRequest(BaseModel):
    text: str = Field(..., max_length=MAX_CHAT_TEXT_CHARS)

async def ensure_session(session_id: str) -> None:
    await DB_POOL.execute(
        "INSERT INTO profiles (session_id) VALUES ($1) ON CONFLICT (session_id) DO NOTHING",
        session_id,
    )

ADD_REMINDER_TOOL = {
    "name": "add_reminder",
    "description": "Save a reminder. Provide reminder_text and 24-hour reminder_time in HH:MM format.",
    "parameters": {
        "type": "object",
        "properties": {
            "reminder_text": {"type": "string", "description": "What to remind the user about."},
            "dosage": {"type": "string", "description": "Optional medication dosage (e.g. 500mg)."},
            "reminder_time": {"type": "string", "description": "24-hour format HH:MM (e.g. 19:30)."},
        },
        "required": ["reminder_text", "reminder_time"],
    },
}

def normalize_reminder_time(raw: str) -> str:
    raw = (raw or "").strip().upper()
    is_pm = "PM" in raw
    is_am = "AM" in raw
    cleaned = re.sub(r"[^\d:]", "", raw)
    try:
        if ":" in cleaned:
            hh, mm = (int(x) for x in cleaned.split(":")[:2])
        else:
            hh, mm = int(cleaned), 0

        if is_pm and hh < 12:
            hh += 12
        elif is_am and hh == 12:
            hh = 0

        return f"{hh:02d}:{mm:02d}"
    except Exception:
        return raw

async def run_tool_call(name: str, args: dict, session_id: str) -> dict:
    if name == "add_reminder":
        reminder_time = normalize_reminder_time(args.get("reminder_time") or "")
        med_id = uuid.uuid4().hex[:8]
        reminder_text = (args.get("reminder_text") or "").strip()
        dosage = (args.get("dosage") or "").strip() or None

        if not reminder_text or not reminder_time:
            return {"ok": False, "error": "Missing reminder details."}

        tz = ZoneInfo(REMINDER_TIMEZONE)
        now = datetime.now(tz)
        try:
            hh, mm = (int(x) for x in reminder_time.split(":"))
            fire_at = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
            if fire_at <= now:
                fire_at += timedelta(days=1)
            status = "pending"
        except Exception:
            status = "failed"
            return {"ok": False, "error": f"Invalid time format: {reminder_time}"}

        await ensure_session(session_id)
        await DB_POOL.execute(
            """INSERT INTO reminders (id, session_id, reminder_text, dosage, reminder_time, fire_at, status)
               VALUES ($1, $2, $3, $4, $5, $6, $7)""",
            med_id, session_id, reminder_text, dosage, reminder_time, fire_at, status,
        )

        med = {
            "id": med_id, "session_id": session_id, "reminder_text": reminder_text,
            "dosage": dosage, "reminder_time": reminder_time,
            "fire_at": fire_at.isoformat() if fire_at else None, "status": status,
        }
        logger.info("[%s] Saved reminder: %s", session_id, med)
        return {"ok": True, "reminder": med}

    return {"ok": False, "error": f"Unknown tool: {name}"}

async def get_history(session_id: str) -> list[dict]:
    rows = await DB_POOL.fetch(
        "SELECT role, content FROM messages WHERE session_id = $1 ORDER BY id ASC LIMIT 16",
        session_id,
    )
    return [{"role": r["role"], "content": r["content"]} for r in rows]

MAX_HISTORY_ENTRIES = 20

async def save_chat_turn(session_id: str, user_text: str, assistant_text: str) -> None:
    try:
        await ensure_session(session_id)
        async with DB_POOL.acquire() as conn:
            await conn.execute(
                """INSERT INTO messages (session_id, role, content)
                   VALUES ($1, 'user', $2), ($1, 'assistant', $3)""",
                session_id, user_text, assistant_text,
            )
            await conn.execute(
                """DELETE FROM messages
                   WHERE session_id = $1 AND id NOT IN (
                       SELECT id FROM messages WHERE session_id = $1 ORDER BY id DESC LIMIT $2
                   )""",
                session_id, MAX_HISTORY_ENTRIES,
            )
    except Exception as e:
        logger.warning("[%s] save_chat_turn error: %r", session_id, e)

# ─── STT (Groq Whisper) ──────────────────────────────────────────────────────
async def stt_groq(audio_bytes: bytes, filename: str = "audio.wav") -> str:
    if GROQ_CLIENT is None:
        raise RuntimeError("Groq client not initialized for Whisper STT")
    transcription = await GROQ_CLIENT.audio.transcriptions.create(
        model=GROQ_STT_MODEL,
        file=(filename, audio_bytes, "audio/wav" if filename.endswith(".wav") else "audio/ogg"),
    )
    return (transcription.text or "").strip()

# ─── LLM PIPELINE (Cerebras 1,800 T/s with Groq Fallback) ───────────────────
LLM_TOOLS = [{"type": "function", "function": ADD_REMINDER_TOOL}]

async def llm_generate(history: list[dict], session_id: str, channel: str = "text") -> str:
    messages = [{"role": "system", "content": get_full_prompt(channel)}] + history
    max_tokens = CHANNEL_MAX_TOKENS.get(channel, 500)

    # 1. Try Cerebras (1,800 T/sec) if configured
    if CEREBRAS_CLIENT is not None and LLM_PROVIDER == "cerebras":
        try:
            model = CEREBRAS_VOICE_MODEL if channel == "voice" else CEREBRAS_TEXT_MODEL
            resp = await CEREBRAS_CLIENT.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                tools=LLM_TOOLS,
            )
            msg = resp.choices[0].message
            if msg.tool_calls:
                for tool_call in msg.tool_calls:
                    try:
                        args = json.loads(tool_call.function.arguments)
                    except Exception:
                        args = {}
                    res = await run_tool_call(tool_call.function.name, args, session_id)
                    if res.get("ok"):
                        return f"Got it — I'll remind you about {res['reminder']['reminder_text']} at {res['reminder']['reminder_time']}."
                return "I couldn't set that reminder — please provide a clear time."
            return (msg.content or "").strip()
        except Exception as e:
            logger.warning("[LLM] Cerebras failed (%r), falling back to Groq", e)

    # 2. Fallback / Primary: Groq (1,000 T/sec)
    if GROQ_CLIENT is not None:
        model = GROQ_VOICE_MODEL if channel == "voice" else GROQ_TEXT_MODEL
        resp = await GROQ_CLIENT.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            tools=LLM_TOOLS,
            tool_choice="auto",
        )
        msg = resp.choices[0].message
        if msg.tool_calls:
            for tool_call in msg.tool_calls:
                try:
                    args = json.loads(tool_call.function.arguments)
                except Exception:
                    args = {}
                res = await run_tool_call(tool_call.function.name, args, session_id)
                if res.get("ok"):
                    return f"Got it — I'll remind you about {res['reminder']['reminder_text']} at {res['reminder']['reminder_time']}."
            return "I couldn't set that reminder — please provide a clear time."
        return (msg.content or "").strip()

    raise RuntimeError("No working LLM provider configured.")

# ─── TTS & AUDIO ─────────────────────────────────────────────────────────────
def _pick_edge_voice(text: str) -> str:
    if any("\u0B80" <= ch <= "\u0BFF" for ch in text): return EDGE_VOICE_MAP["ta"]
    if any("\u0900" <= ch <= "\u097F" for ch in text): return EDGE_VOICE_MAP["hi"]
    if any("\u0C00" <= ch <= "\u0C7F" for ch in text): return EDGE_VOICE_MAP["te"]
    if any("\u0D00" <= ch <= "\u0D7F" for ch in text): return EDGE_VOICE_MAP["ml"]
    return TTS_VOICE if TTS_VOICE else EDGE_VOICE_MAP["en"]

async def synthesise(text: str) -> bytes:
    import edge_tts
    voice = _pick_edge_voice(text)
    tts = edge_tts.Communicate(text=text, voice=voice, rate="+10%", pitch="-2Hz")
    chunks = bytearray()
    async for chunk in tts.stream():
        if chunk["type"] == "audio":
            chunks.extend(chunk["data"])
    return bytes(chunks)

def mp3_to_pcm_bytes(mp3_bytes: bytes, sample_rate: int = 16000) -> bytes:
    import miniaudio
    try:
        decoded = miniaudio.decode(
            mp3_bytes,
            output_format=miniaudio.SampleFormat.SIGNED16,
            nchannels=1,
            sample_rate=sample_rate,
        )
        return decoded.samples.tobytes()
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Audio decode failed: {e}")

def build_wav_header(pcm_bytes: bytes, sample_rate: int = 16000, channels: int = 1, bits: int = 16) -> bytes:
    data_size   = len(pcm_bytes)
    byte_rate   = sample_rate * channels * bits // 8
    block_align = channels * bits // 8
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + data_size,
        b"WAVE",
        b"fmt ",
        16,
        1,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        b"data",
        data_size,
    )
    out = bytearray(44 + data_size)
    out[:44] = header
    out[44:] = pcm_bytes
    return bytes(out)

async def mp3_to_wav_bytes(mp3_bytes: bytes, sample_rate: int = 16000) -> bytes:
    pcm = await asyncio.to_thread(mp3_to_pcm_bytes, mp3_bytes, sample_rate)
    return build_wav_header(pcm, sample_rate)

def safe_header_value(text: str) -> str:
    cleaned = re.sub(r"[\r\n]+", " ", text).strip()
    return urllib.parse.quote(cleaned)

# ─── REMINDERS BACKGROUND SCHEDULER ──────────────────────────────────────────
async def send_whatsapp_message(to: str, text: str) -> None:
    if not WHATSAPP_ACCESS_TOKEN or not WHATSAPP_PHONE_NUMBER_ID:
        return
    url = f"https://graph.facebook.com/v22.0/{WHATSAPP_PHONE_NUMBER_ID}/messages"
    headers = {"Authorization": f"Bearer {WHATSAPP_ACCESS_TOKEN}", "Content-Type": "application/json"}
    payload = {"messaging_product": "whatsapp", "to": to, "type": "text", "text": {"body": text}}
    await HTTP_CLIENT.post(url, headers=headers, json=payload, timeout=10)

async def reminder_scheduler_loop() -> None:
    tz = ZoneInfo(REMINDER_TIMEZONE)
    logger.info("[Scheduler] Loop started (%s)", REMINDER_TIMEZONE)
    try:
        while True:
            try:
                now = datetime.now(tz)
                cutoff = now - timedelta(hours=24)
                await DB_POOL.execute(
                    "DELETE FROM reminders WHERE status IN ('sent','failed','delivered') AND fire_at < $1",
                    cutoff,
                )

                due_rows = await DB_POOL.fetch(
                    "SELECT * FROM reminders WHERE status = 'pending' AND fire_at <= $1", now
                )
                for row in due_rows:
                    med = dict(row)
                    session_id = med["session_id"]
                    text = f"⏰ Reminder: {med['reminder_text']}" + (f" ({med['dosage']})" if med.get("dosage") else "")
                    if session_id.startswith("whatsapp_"):
                        phone = session_id[len("whatsapp_"):]
                        await send_whatsapp_message(phone, text)
                        await DB_POOL.execute("UPDATE reminders SET status='sent' WHERE id=$1", med["id"])
            except Exception as e:
                logger.exception("[Scheduler] error: %r", e)

            await asyncio.sleep(30)
    except asyncio.CancelledError:
        raise

async def fetch_and_claim_due_reminders(session_id: str) -> list[dict]:
    rows = await DB_POOL.fetch(
        """UPDATE reminders
           SET status = 'delivered'
           WHERE id IN (
               SELECT id FROM reminders
               WHERE session_id = $1 AND status = 'pending' AND fire_at <= now()
               FOR UPDATE SKIP LOCKED
           )
           RETURNING id, reminder_text, dosage""",
        session_id,
    )
    return [dict(r) for r in rows]

# ─── PRIMARY ESP32 VOICE ENDPOINT (/talk) ───────────────────────────────────
@app.post("/talk")
async def talk(
    audio:        UploadFile             = File(...),
    format:       Literal["wav", "mp3"]  = Query(default="wav"),
    x_session_id: str | None             = Header(default=None),
):
    t_start = time.time()
    session_id = x_session_id or "default"

    audio_bytes = await audio.read()
    if not audio_bytes:
        raise HTTPException(status_code=400, detail="Empty audio upload")

    if audio_bytes[:4] == b"RIFF" and audio_bytes[8:12] == b"WAVE":
        wav_bytes = audio_bytes
    else:
        wav_bytes = build_wav_header(audio_bytes, sample_rate=16000, channels=1, bits=16)

    # 1. Parallel: STT + History + Reminders
    t1 = time.time()
    stt_task = stt_groq(wav_bytes)
    history_task = get_history(session_id)
    reminders_task = fetch_and_claim_due_reminders(session_id)

    transcript, history, due = await asyncio.gather(stt_task, history_task, reminders_task)
    stt_ms = int((time.time() - t1) * 1000)

    if not transcript.strip():
        raise HTTPException(status_code=422, detail="Empty transcription")

    history.append({"role": "user", "content": transcript.strip()})
    if due:
        note = "; ".join(r["reminder_text"] + (f" ({r['dosage']})" if r["dosage"] else "") for r in due)
        history.append({"role": "system", "content": f"Due reminders: {note}"})

    # 2. Ultra-Fast LLM (Cerebras @ 1,800 T/s or Groq @ 1,000 T/s)
    t2 = time.time()
    ai_reply = await llm_generate(history, session_id, channel="voice")
    llm_ms = int((time.time() - t2) * 1000)
    ai_reply_for_tts = truncate_for_voice(ai_reply)

    # 3. Parallel: TTS + Background DB Save
    t3 = time.time()
    tts_task = synthesise(ai_reply_for_tts)
    db_save_task = save_chat_turn(session_id, transcript.strip(), ai_reply)

    mp3_bytes, _ = await asyncio.gather(tts_task, db_save_task)
    tts_ms = int((time.time() - t3) * 1000)

    # 4. Format output
    if format == "wav":
        out_bytes = await mp3_to_wav_bytes(mp3_bytes)
        media_type = "audio/wav"
    else:
        out_bytes = mp3_bytes
        media_type = "audio/mpeg"

    total_ms = int((time.time() - t_start) * 1000)
    logger.info("[%s] Total %dms (STT=%dms, LLM=%dms, TTS=%dms) -> %r",
                session_id, total_ms, stt_ms, llm_ms, tts_ms, ai_reply_for_tts)

    return Response(
        content=out_bytes,
        media_type=media_type,
        headers={
            "X-Transcript":    safe_header_value(transcript.strip()),
            "X-Reply":         safe_header_value(ai_reply_for_tts),
            "X-Session-ID":    session_id,
            "X-Latency-STT":   str(stt_ms),
            "X-Latency-LLM":   str(llm_ms),
            "X-Latency-TTS":   str(tts_ms),
            "X-Latency-Total": str(total_ms),
        },
    )

@app.post("/chat")
async def chat(
    body:         ChatRequest,
    x_session_id: str | None = Header(default=None),
    x_channel:    str | None = Header(default=None),
):
    session_id = x_session_id or "default"
    channel = x_channel.strip().lower() if x_channel else "text"
    if channel not in CHANNEL_PROMPTS:
        channel = "text"

    history = await get_history(session_id)
    history.append({"role": "user", "content": body.text.strip()})

    ai_reply = await llm_generate(history, session_id, channel=channel)
    await save_chat_turn(session_id, body.text.strip(), ai_reply)

    return JSONResponse({
        "session_id": session_id,
        "channel":    channel,
        "message":    body.text.strip(),
        "reply":      ai_reply,
    })

@app.get("/health")
@app.get("/ping")
def health():
    return {
        "status":        "ok",
        "version":       __version__,
        "primary_llm":   LLM_PROVIDER,
        "cerebras_ready": bool(CEREBRAS_API_KEY),
        "groq_ready":     bool(GROQ_API_KEY),
    }

@app.get("/db-ping")
async def db_ping():
    try:
        await DB_POOL.fetchval("SELECT 1")
        return {"db": "ok"}
    except Exception as e:
        return JSONResponse(status_code=503, content={"db": "error", "detail": str(e)})

@app.get("/webhook")
async def whatsapp_verify(
    hub_mode: str = Query(alias="hub.mode"),
    hub_verify_token: str = Query(alias="hub.verify_token"),
    hub_challenge: str = Query(alias="hub.challenge"),
):
    if hub_mode == "subscribe" and WHATSAPP_VERIFY_TOKEN and hub_verify_token == WHATSAPP_VERIFY_TOKEN:
        return Response(content=hub_challenge, media_type="text/plain")
    return Response(status_code=403)