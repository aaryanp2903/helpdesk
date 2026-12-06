import json, re
import anthropic
from . import config
from .retrieval import search

_client = anthropic.Anthropic(api_key=config.ANTHROPIC_API_KEY)

SYSTEM = """You are a college helpdesk voice assistant for students.
Answer ONLY using the numbered excerpts. Never use outside knowledge.
Reply in short, natural Hinglish (Roman script), max 2 sentences, no markdown,
because the answer is read aloud. Copy dates, amounts and numbers exactly as in the excerpt.
If the excerpts do not clearly answer the question, set supported to false.
Return ONLY JSON: {"supported": true|false, "source_id": <excerpt number>, "answer": "..."}"""


def _numbers(s):
    return set(re.findall(r"\d+", s))


def _parse(raw):
    m = re.search(r"\{.*\}", raw, re.S)
    return json.loads(m.group(0)) if m else {}


def _idk(hits, reason):
    return {"known": False, "answer": config.IDK_TEXT, "source": None,
            "reason": reason, "top_score": hits[0]["dense"] if hits else 0.0}


def answer(question):
    hits = search(question)
    # Gate 1: retrieval too weak -> don't even call the LLM (saves time and avoids made-up answers)
    if not hits or hits[0]["dense"] < config.MIN_SCORE:
        return _idk(hits, "low_retrieval_score")

    context = "\n\n".join(f"[{i}] ({h['doc']}, p.{h['page']}) {h['text']}"
                          for i, h in enumerate(hits))
    msg = _client.messages.create(
        model=config.LLM_MODEL, max_tokens=300, temperature=0, system=SYSTEM,
        messages=[{"role": "user",
                   "content": f"Excerpts:\n{context}\n\nQuestion: {question}"}],
    )
    try:
        data = _parse(msg.content[0].text)
        src = hits[int(data["source_id"])]
    except Exception:
        return _idk(hits, "bad_model_output")

    if not data.get("supported"):
        return _idk(hits, "model_says_unsupported")

    # Gate 2: every number/date in the answer must appear in the cited excerpt
    if not _numbers(data["answer"]) <= _numbers(src["text"]):
        return _idk(hits, "number_not_in_source")

    return {"known": True, "answer": data["answer"],
            "source": {"doc": src["doc"], "page": src["page"], "snippet": src["text"][:300]},
            "top_score": hits[0]["dense"]}