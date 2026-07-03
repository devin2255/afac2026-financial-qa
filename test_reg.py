import json
from src.utils.helpers import load_config, load_env
from src.agent.agent import FinancialQAAgent

def main():
    load_env()
    config = load_config()
    config["agent"]["use_dynamic_memory"] = False
    config["agent"]["use_retrieval"] = True
    config["agent"]["use_structured_facts"] = True
    
    agent = FinancialQAAgent(config=config)
    questions = json.load(open("data/raw_dataset/questions/group_a/regulatory_questions.json", encoding="utf-8"))
    
    for q in questions:
        if q['qid'] == 'reg_a_014':
            print(f"Q: {q['question']}")
            
            evidences = agent._load_evidence(q)
            documents = {ev.doc_id: ev.content for ev in evidences if ev.content and not ev.content.startswith("[文档")}
            packet = agent.evidence_builder.build(q, documents)
            for idx, item in enumerate(packet.unique_items()):
                print(f"Chunk {idx}: [{item.doc_id}] {item.text[:100].replace(chr(10), ' ')}")
            break

if __name__ == "__main__":
    main()