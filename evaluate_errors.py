import json
import sys
import codecs
sys.stdout = codecs.getwriter("utf-8")(sys.stdout.detach())
from src.utils.helpers import load_config, load_env
from src.agent.agent import FinancialQAAgent

def main():
    load_env()
    config = load_config()
    config["agent"]["use_dynamic_memory"] = False
    
    agent = FinancialQAAgent(config=config)
    q = json.load(open("data/raw_dataset/questions/group_a/financial_contracts_questions.json", encoding="utf-8"))[9] # fc_a_010
    ans, ev, usage = agent.answer_question(q)
    print("Question 10 (fc_a_010) Answer:", ans)

if __name__ == "__main__":
    main()