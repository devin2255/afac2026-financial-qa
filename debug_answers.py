import json

questions = []
for f in ["insurance", "regulatory", "financial_contracts", "financial_reports", "research"]:
    try:
        data = json.load(open(f"data/raw_dataset/questions/group_a/{f}_questions.json", encoding="utf-8"))
        questions.extend([q for q in data if q.get("split") == "A"])
    except Exception as e:
        print("err", e)

res = json.load(open("output/results_a.json", encoding="utf-8"))

for q in questions[:5]: # just look at a few
    qid = q["qid"]
    print(f"[{qid}] {q['domain']}")
    print(f"Q: {q['question']}")
    for k, v in q['options'].items():
        print(f"  {k}: {v}")
    print(f"Model Answer: {res.get(qid, {}).get('answer')}")
    print("-" * 50)