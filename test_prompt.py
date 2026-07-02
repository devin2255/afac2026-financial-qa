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
    questions = json.load(open("data/raw_dataset/questions/group_a/research_questions.json", encoding="utf-8"))
    
    # 001
    q1 = questions[0]
    doc1 = agent._load_evidence(q1)
    d1 = {ev.doc_id: ev.content for ev in doc1}
    p1 = agent.evidence_builder.build(q1, d1)
    
    # 002
    q2 = questions[1]
    doc2 = agent._load_evidence(q2)
    d2 = {ev.doc_id: ev.content for ev in doc2}
    p2 = agent.evidence_builder.build(q2, d2)
    
    try:
        print("Q1 Option C Evidence:")
        for item in p1.options["C"].items:
            print(item.text[:100].replace('\n', ' ').encode('gbk', 'replace').decode('gbk'))
            
        print("\nQ2 Option D Evidence:")
        for item in p2.options["D"].items:
            print(item.text[:100].replace('\n', ' ').encode('gbk', 'replace').decode('gbk'))
    except Exception as e:
        print(e)

if __name__ == "__main__":
    main()