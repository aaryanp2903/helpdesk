import json, time
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from . import config
from .answer import answer
from .speech import synthesize, transcribe

app = FastAPI()


@app.post("/api/ask")
async def ask(audio: UploadFile = File(None), text: str = Form(None)):
    t0 = time.perf_counter()
    if audio is not None:
        question = transcribe(await audio.read(), audio.filename or "audio.webm")
    else:
        question = (text or "").strip()
    t1 = time.perf_counter()

    if not question:
        return {"question": "", "known": False,
                "answer": "Aawaz clear nahi aayi, dobara bolke dekhiye.", "source": None}

    res = answer(question)
    t2 = time.perf_counter()
    res.update(question=question,
               timings={"stt_s": round(t1 - t0, 2), "answer_s": round(t2 - t1, 2)})
    return res


class TTSReq(BaseModel):
    text: str


@app.post("/api/tts")
async def tts(req: TTSReq):
    return Response(await synthesize(req.text), media_type="audio/mpeg")


class LogReq(BaseModel):
    total_s: float  # stop recording -> audio starts playing (measured in browser)
    known: bool


@app.post("/api/log")
async def log(req: LogReq):
    with open(config.LOG_FILE, "a") as f:
        f.write(json.dumps(req.model_dump()) + "\n")
    return {"ok": True}


@app.get("/api/stats")
async def stats():
    """Median reply start time and % under 3s."""
    try:
        rows = [json.loads(l) for l in open(config.LOG_FILE)]
    except FileNotFoundError:
        return {"n": 0}
    t = sorted(r["total_s"] for r in rows)
    return {"n": len(t), "median_s": t[len(t) // 2],
            "pct_under_3s": round(100 * sum(x < 3 for x in t) / len(t), 1)}


app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
async def home():
    return FileResponse("static/index.html")