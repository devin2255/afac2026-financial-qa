import json

data = json.load(open('output/results_a.json', encoding='utf-8'))
for qid in sorted(data.keys()):
    if data[qid]['domain'] == 'insurance':
        print(f"{qid}: {data[qid]['answer']}")