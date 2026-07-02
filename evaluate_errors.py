import json

a = json.load(open('output/results_a.json', encoding='utf-8'))
for qid, v in a.items():
    if v['domain'] == 'financial_contracts' and len(v['answer']) > 1 and v.get('rule_source'):
        print(qid, v['answer'])