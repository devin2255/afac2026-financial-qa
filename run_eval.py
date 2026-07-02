import json
from src.utils.helpers import load_config, load_env
from src.agent.agent import FinancialQAAgent

def main():
    load_env()
    config = load_config()
    
    # 强制关闭多轮动态记忆，开启 RAG 和 结构化事实
    config["agent"]["use_dynamic_memory"] = False
    config["agent"]["use_retrieval"] = False
    config["agent"]["use_structured_facts"] = True
    
    agent = FinancialQAAgent(config=config)
    
    q = {
        "qid": "fin_a_001",
        "domain": "financial_reports",
        "split": "A",
        "question": "根据比亚迪连续两年的年度报告，下列关于公司经营业绩变化的描述中，哪些是准确的？",
        "options": {
            "A": "2024 年营业收入较 2023 年实现增长",
            "B": "2024 年归属于上市公司股东的净利润出现下滑",
            "C": "2024 年经营活动产生的现金流量净额优于 2023 年",
            "D": "2024 年研发投入占营业收入的比例较 2023 年有所上升"
        },
        "answer_format": "multi",
        "type": "财务指标对比分析",
        "doc_ids": ["annual_byd_2024_report"]
    }
    
    ans, ev, usage = agent.answer_question(q)
    print("Answer:", ans)
    print("Tokens:", usage)

if __name__ == "__main__":
    main()