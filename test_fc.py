import json
from src.data.doc_registry import DocumentRegistry

q = json.load(open("data/raw_dataset/questions/group_a/financial_contracts_questions.json", encoding="utf-8"))[2]
print(q["question"])
for k,v in q["options"].items():
    print(k, v)
    
for doc_id in q["doc_ids"]:
    source = reg.find("financial_contracts", doc_id)
    text = reg.read_text(source)
    print(f"--- DOC: {doc_id} ---")
    print(text[:500])
