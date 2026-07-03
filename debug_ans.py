import json

data = json.load(open('output/results_a.json', encoding='utf-8'))
multi_count = 0
single_count = 0
for k, v in data.items():
    if len(v['answer']) > 1:
        multi_count += 1
    else:
        single_count += 1
print(f"Multi-answer: {multi_count}, Single-answer: {single_count}")