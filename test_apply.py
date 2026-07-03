import json
from src.structure.schema import read_jsonl
from scripts.apply_rule_answers import apply_contract_rules
from src.agent.run import load_questions
from pathlib import Path
from src.utils.helpers import load_config

config = load_config()
q_list = load_questions(Path(config["data"]["questions_dir"]), "A")
q_map = {q["qid"]: q for q in q_list}

results = json.load(open('output/results_a.json', encoding='utf-8'))
facts = read_jsonl("output/structured_facts/all.jsonl")

print("Facts loaded:", len(facts))
print("Questions loaded:", len(q_map))

updated, changed = apply_contract_rules(results, q_map, facts)
print("Changed:", changed)

from src.rules.contract_solver import ContractFactTable, solve_contract_question
table = ContractFactTable.from_rows(facts)
ans = solve_contract_question(q_map["fc_a_001"], table)
print("Solve fc_a_001 manually:", ans)