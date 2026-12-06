import re
import edge_tts
from groq import Groq
from . import config

_groq = Groq(api_key=config.GROQ_API_KEY)

# Bias Whisper toward Roman-script Hinglish and college vocabulary
STT_PROMPT = ("Hinglish college questions: exam form ki last date kya hai, fees, backlog, "
              "timetable, hostel, scholarship, bonafide certificate, admit card, re-evaluation")

# Fill this from real mistakes you see while testing (wrong -> right)
FIXES = {
    r"\bexam foam\b": "exam form",
    r"\bback log\b": "backlog",
    r"\bbona fide\b": "bonafide",
    r"\badmit car\b": "admit card",
    r"\blast date ki\b": "last date kya",
}


def fix_transcript(text):
    for pat, rep in FIXES.items():
        text = re.sub(pat, rep, text, flags=re.I)
    return text.strip()


def transcribe(audio_bytes, filename="audio.webm"):
    r = _groq.audio.transcriptions.create(
        file=(filename, audio_bytes), model=config.STT_MODEL,
        prompt=STT_PROMPT, response_format="text", temperature=0)
    return fix_transcript(r if isinstance(r, str) else r.text)


async def synthesize(text):
    comm = edge_tts.Communicate(text, config.TTS_VOICE)
    audio = b""
    async for ev in comm.stream():
        if ev["type"] == "audio":
            audio += ev["data"]
    return audio