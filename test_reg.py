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
            for k, v in q['options'].items():
                print(f"  {k}: {v}")
                
            ans, ev, usage = agent.answer_question(q)
            print("Answer:", ans)
            print("Tokens:", usage)
            break

if __name__ == "__main__":
    main()