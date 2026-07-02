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
    questions = json.load(open("data/raw_dataset/questions/group_a/insurance_questions.json", encoding="utf-8"))
    
    for q in questions[3:4]: # ins_a_004
        print(f"Q: {q['question']}")
        for k, v in q['options'].items():
            print(f"  {k}: {v}")
            
        ans, ev, usage = agent.answer_question(q)
        print("Answer:", ans)

if __name__ == "__main__":
    main()