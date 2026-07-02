import json

data = json.load(open('output/results_a.json', encoding='utf-8'))
from collections import defaultdict
domains = defaultdict(list)
for k, v in data.items():
    domains[v['domain']].append(v)

for d, items in domains.items():
    print(f"[{d}] Total: {len(items)}")
    for item in items[:2]:
        print(f"  {item['qid']}: {item['answer']}")