"""
Sarvam AI voice helpers: speech-to-text (STT) and text-to-speech (TTS) over plain REST.

Needs SARVAM_API_KEY in your .env file. Optional settings:
    SARVAM_TTS_MODEL    (default bulbul:v3)
    SARVAM_TTS_SPEAKER  (default shubh)
    SARVAM_STT_MODEL    (default: the API's own default model)
"""

import base64
import io
import os
import re
import wave

import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("SARVAM_API_KEY")
BASE_URL = os.getenv("SARVAM_BASE_URL", "https://api.sarvam.ai").rstrip("/")
STT_MODEL = os.getenv("SARVAM_STT_MODEL")  # optional
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "shubh")

MAX_AUDIO_SECONDS = 30   # the REST speech-to-text limit per request
TTS_CHUNK_CHARS = 1800   # the API accepts up to 2,500 characters per request
TTS_MAX_CHUNKS = 3       # speak at most ~5,400 characters

LANGUAGES = {
    "English": "en-IN",
    "Hindi": "hi-IN",
    "Marathi": "mr-IN",
    "Gujarati": "gu-IN",
    "Tamil": "ta-IN",
    "Telugu": "te-IN",
    "Kannada": "kn-IN",
    "Malayalam": "ml-IN",
    "Bengali": "bn-IN",
    "Punjabi": "pa-IN",
    "Odia": "od-IN",
}

# Unicode ranges used to guess the language of a reply from its script
_SCRIPTS = [
    ("bn-IN", "\u0980", "\u09ff"),
    ("pa-IN", "\u0a00", "\u0a7f"),
    ("gu-IN", "\u0a80", "\u0aff"),
    ("od-IN", "\u0b00", "\u0b7f"),
    ("ta-IN", "\u0b80", "\u0bff"),
    ("te-IN", "\u0c00", "\u0c7f"),
    ("kn-IN", "\u0c80", "\u0cff"),
    ("ml-IN", "\u0d00", "\u0d7f"),
]


def enabled() -> bool:
    return bool(API_KEY)


def _headers() -> dict:
    return {"api-subscription-key": API_KEY}


# ---------------------------------------------------------------- speech to text
def audio_seconds(wav_bytes: bytes) -> float:
    try:
        with wave.open(io.BytesIO(wav_bytes)) as w:
            return w.getnframes() / float(w.getframerate())
    except Exception:
        return 0.0


def transcribe(wav_bytes: bytes) -> tuple[str, str | None]:
    """Return (transcript, detected_language_code). Language is auto-detected."""
    if not enabled():
        raise RuntimeError("SARVAM_API_KEY is not set in .env")
    if audio_seconds(wav_bytes) > MAX_AUDIO_SECONDS:
        raise RuntimeError(f"Recording is longer than {MAX_AUDIO_SECONDS} seconds. Please keep it shorter.")

    def _call(with_language: bool) -> requests.Response:
        data = {}
        if with_language:
            data["language_code"] = "unknown"  # ask the API to auto-detect
        if STT_MODEL:
            data["model"] = STT_MODEL
        return requests.post(
            f"{BASE_URL}/speech-to-text",
            headers=_headers(),
            files={"file": ("speech.wav", wav_bytes, "audio/wav")},
            data=data,
            timeout=60,
        )

    r = _call(with_language=True)
    if r.status_code == 400:  # some models reject the language hint; retry without it
        r = _call(with_language=False)
    if r.status_code != 200:
        raise RuntimeError(f"Sarvam speech-to-text error {r.status_code}: {r.text[:200]}")
    body = r.json()
    return (body.get("transcript") or "").strip(), body.get("language_code")


# ---------------------------------------------------------------- text to speech
def clean_for_speech(text: str) -> str:
    """Strip markdown, tables and file citations so the voice reads naturally."""
    text = re.sub(r"【[^】]*】", "", text)
    text = re.sub(r"\[[^\]]*\.(?:txt|pdf|md)[^\]]*\]", "", text, flags=re.I)
    text = re.sub(r"^\s*\|?[\s:\-|]+\|[\s:\-|]*$", "", text, flags=re.M)  # table separator rows
    text = text.replace("|", ", ")
    text = re.sub(r"[*#`_>]+", "", text)
    text = re.sub(r"^\s*[-•]\s+", "", text, flags=re.M)
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"^\s*,\s*|\s*,\s*$", "", text, flags=re.M)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{2,}", "\n", text)
    return text.strip()


def guess_language(text: str, detected: str | None = None) -> str:
    """Pick a TTS language code from the script of the reply."""
    for code, lo, hi in _SCRIPTS:
        if any(lo <= ch <= hi for ch in text):
            return code
    if any("\u0900" <= ch <= "\u097f" for ch in text):  # Devanagari: Hindi or Marathi
        return "mr-IN" if detected == "mr-IN" else "hi-IN"
    return "en-IN"


def _split(text: str, limit: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?\u0964])\s+|\n", text)
    chunks, current = [], ""
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        if len(current) + len(s) + 1 > limit and current:
            chunks.append(current)
            current = ""
        while len(s) > limit:  # a single very long sentence
            chunks.append(s[:limit])
            s = s[limit:]
        current = f"{current} {s}".strip()
    if current:
        chunks.append(current)
    return chunks


def _merge_wavs(parts: list[bytes]) -> bytes:
    if len(parts) == 1:
        return parts[0]
    try:
        with wave.open(io.BytesIO(parts[0])) as w0:
            params = w0.getparams()
        out = io.BytesIO()
        with wave.open(out, "wb") as wo:
            wo.setparams(params)
            for p in parts:
                with wave.open(io.BytesIO(p)) as w:
                    wo.writeframes(w.readframes(w.getnframes()))
        return out.getvalue()
    except Exception:
        return parts[0]  # fall back to the first part if merging fails


def speak(text: str, language_code: str = "en-IN") -> bytes:
    """Convert text to speech. Returns WAV bytes ready for st.audio()."""
    if not enabled():
        raise RuntimeError("SARVAM_API_KEY is not set in .env")
    cleaned = clean_for_speech(text)
    if not cleaned:
        raise RuntimeError("Nothing to speak.")

    parts = []
    for chunk in _split(cleaned, TTS_CHUNK_CHARS)[:TTS_MAX_CHUNKS]:
        r = requests.post(
            f"{BASE_URL}/text-to-speech",
            headers={**_headers(), "Content-Type": "application/json"},
            json={
                "text": chunk,
                "language_code": language_code,
                "target_language_code": language_code,  # older docs use this name; unknown fields are ignored
                "model": TTS_MODEL,
                "speaker": TTS_SPEAKER,
            },
            timeout=60,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Sarvam text-to-speech error {r.status_code}: {r.text[:200]}")
        audios = r.json().get("audios") or []
        if not audios:
            raise RuntimeError("Sarvam returned no audio.")
        parts.append(base64.b64decode(audios[0]))
    return _merge_wavs(parts)
