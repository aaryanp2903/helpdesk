"""Run from project root:  python -m eval.run_eval"""
import csv
from app import config
from app.answer import answer
from app.retrieval import search

rows = list(csv.DictReader(open("eval/questions.csv", encoding="utf-8")))
correct, fails = 0, []

for r in rows:
    res = answer(r["question"])
    if r["answerable"] == "1":
        ok = (res["known"]
              and res["source"]["doc"] == r["expected_doc"]
              and r["expected_answer_contains"].lower() in res["answer"].lower())
    else:
        ok = not res["known"]
    correct += ok
    if not ok:
        fails.append((r["question"], res.get("reason"), res["answer"]))

print(f"\nCorrect: {correct}/{len(rows)}   (goal: 50/60)")
for q, why, a in fails:
    print(f"  FAIL: {q} | {why} | {a[:80]}")

# Threshold sweep: where should MIN_SCORE sit?
print("\nMIN_SCORE sweep (retrieval gate only):")
scored = [(float(search(r["question"])[0]["dense"]), r["answerable"] == "1") for r in rows]
for th in [x / 100 for x in range(70, 92, 2)]:
    wrongly_refused = sum(1 for s, a in scored if a and s < th)
    wrongly_answered = sum(1 for s, a in scored if not a and s >= th)
    print(f"  {th:.2f}  refused-but-answerable={wrongly_refused}  answered-but-out-of-scope={wrongly_answered}")