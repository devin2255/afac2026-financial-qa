import json
from src.rules.contract_solver import ContractFactTable, solve_contract_question, evaluate_contract_option
from src.structure.schema import read_jsonl

questions = json.load(open("data/raw_dataset/questions/group_a/financial_contracts_questions.json", encoding="utf-8"))
facts = read_jsonl("output/structured_facts/all.jsonl")
table = ContractFactTable.from_rows(facts)

for q in questions:
    print(f"[{q['qid']}]")
    print(f"  Q: {q['question']}")
    for k, v in q['options'].items():
        verdict = evaluate_contract_option(str(v), q, table)
        print(f"  {k}: {v} -> {verdict}")
    ans = solve_contract_question(q, table)
    print(f"  Solver Answer: {ans}")
    print("-" * 50)