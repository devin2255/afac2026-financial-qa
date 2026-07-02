import json
from src.utils.helpers import load_config
from src.agent.agent import FinancialQAAgent
from src.agent.agent import Evidence

def main():
    config = load_config()
    
    q = {
        "qid": "fin_a_001",
        "domain": "financial_reports",
        "split": "A",
        "question": "根据比亚迪连续两年的年度报告，下列关于公司经营业绩变化的描述中，哪些是准确的？",
        "options": {
            "A": "2025 年营业收入较 2024 年实现增长",
            "B": "2025 年归属于上市公司股东的净利润出现下滑",
            "C": "2025 年经营活动产生的现金流量净额优于 2024 年",
            "D": "2025 年研发投入占营业收入的比例较 2024 年有所下降"
        },
        "answer_format": "multi",
        "type": "财务指标对比分析",
        "doc_ids": ["1", "2"]
    }
    
    evidences = [
        Evidence("1", "【文档 1】\n比亚迪2024年报：营业收入100亿，归属于上市公司股东的净利润10亿，经营活动产生的现金流量净额5亿，研发投入占营业收入的比例5%。", "fin/1"),
        Evidence("2", "【文档 2】\n比亚迪2025年报：营业收入120亿，归属于上市公司股东的净利润8亿，经营活动产生的现金流量净额6亿，研发投入占营业收入的比例4%。", "fin/2")
    ]
    
    # 强制开启多轮动态记忆
    config["agent"]["use_dynamic_memory"] = True
    config["agent"]["use_retrieval"] = True
    agent_dyn = FinancialQAAgent(config=config)
    agent_dyn._doc_cache[("financial_reports", "1")] = evidences[0].content
    agent_dyn._doc_cache[("financial_reports", "2")] = evidences[1].content

    print("\n=== DYNAMIC MEMORY ===")
    ans, _, _ = agent_dyn.answer_question(q)
    print("Answer:", ans)
    print("Working Memory:")
    print(agent_dyn.memory.get_compressed_memory())

if __name__ == "__main__":
    from src.utils.helpers import load_env
    load_env()
    main()
