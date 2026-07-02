import json
import os
from pathlib import Path
from src.utils.helpers import load_config, load_env
from src.agent.agent import FinancialQAAgent

def main():
    load_env()
    config = load_config()
    config["agent"]["use_dynamic_memory"] = False
    config["agent"]["use_retrieval"] = True
    config["agent"]["use_structured_facts"] = True
    
    agent = FinancialQAAgent(config=config)
    try:
        b_questions = json.load(open("data/raw_dataset/questions/group_b/financial_reports_questions.json", encoding="utf-8"))
        print(f"Loaded {len(b_questions)} B questions")
    except:
        print("No group B questions found")

if __name__ == "__main__":
    main()