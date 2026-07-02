import tempfile
import unittest
from pathlib import Path

from src.agent.agent import FinancialQAAgent, PromptBuilder
from src.agent.evidence import EvidenceBuilder
from src.structure.fact_index import StructuredFactIndex


class AgentStructuredPromptingTests(unittest.TestCase):
    def test_prompt_builder_includes_structured_facts_before_raw_evidence(self):
        question = {
            "qid": "fin_a_001",
            "domain": "financial_reports",
            "question": "比亚迪2024年营业收入是多少？",
            "options": {"A": "7771.02亿元"},
            "answer_format": "mcq",
        }
        packet = EvidenceBuilder(top_k_per_option=1).build(
            question,
            {"annual_byd_2024_report": "营业收入7771.02亿元。"},
        )
        facts = [
            StructuredFactIndex.item_from_row(
                {
                    "domain": "financial_reports",
                    "doc_id": "annual_byd_2024_report",
                    "fact_type": "financial_metric",
                    "entity": "比亚迪",
                    "period": "2024",
                    "metric": "营业收入",
                    "value": "7771.02",
                    "unit": "亿元",
                    "source": {"doc_id": "annual_byd_2024_report", "text": "营业收入7771.02亿元。"},
                    "metadata": {},
                },
                score=5.0,
            )
        ]

        prompt = PromptBuilder().build_evidence_prompt(question, packet, structured_facts=facts)

        self.assertLess(prompt.index("【结构化事实1】"), prompt.index("题目证据包"))
        self.assertIn("比亚迪 2024 营业收入 = 7771.02亿元", prompt)

    def test_agent_loads_structured_fact_index_from_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all.jsonl"
            path.write_text(
                '{"domain":"regulatory","doc_id":"csrc_0001","fact_type":"regulatory_article","source":{"doc_id":"csrc_0001","text":"第十条 信息披露应真实。"},"metadata":{"article_no":"第十条"}}\n',
                encoding="utf-8",
            )
            agent = FinancialQAAgent(
                {
                    "model": {"name": "qwen-plus", "api_base": "unused", "temperature": 0.0},
                    "data": {
                        "processed_pymupdf4llm_dir": "unused",
                        "raw_dir": "unused",
                        "structured_facts_path": str(path),
                    },
                    "agent": {"use_retrieval": True, "use_structured_facts": True},
                },
                llm_client=object(),
            )

            facts = agent._load_structured_facts_for_question(
                {
                    "domain": "regulatory",
                    "doc_ids": ["csrc_0001"],
                    "question": "第十条要求什么？",
                    "options": {"A": "信息披露应真实"},
                }
            )

        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0].metadata["article_no"], "第十条")


if __name__ == "__main__":
    unittest.main()
