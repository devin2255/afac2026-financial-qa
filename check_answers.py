import json
from src.utils.helpers import load_config
from src.agent.run import load_questions
from pathlib import Path

config = load_config()
q_list = load_questions(Path(config["data"]["questions_dir"]), "A")
q_map = {q["qid"]: q for q in q_list}

res = json.load(open('output/results_a.json', encoding='utf-8'))
for qid, v in res.items():
    q = q_map[qid]
    if q["answer_format"] == "multi" and len(v["answer"]) == 1:
        print(f"Multi with single answer: {qid} -> {v['answer']}")