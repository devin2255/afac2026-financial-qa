import json

q = json.load(open('data/raw_dataset/questions/group_a/insurance_questions.json', encoding='utf-8'))[2]
with open('debug_opts.txt', 'w', encoding='utf-8') as f:
    json.dump(q['options'], f, ensure_ascii=False, indent=2)