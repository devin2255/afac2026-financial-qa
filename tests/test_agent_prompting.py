import unittest

from src.agent.agent import FinancialQAAgent, PromptBuilder
from src.agent.evidence import EvidenceBuilder
from src.utils.llm_client import LLMResponse, TokenUsage


class AgentPromptingTests(unittest.TestCase):
    def test_evidence_prompt_uses_option_level_context_instead_of_blind_prefix(self):
        question = {
            "qid": "fin_a_001",
            "domain": "financial_reports",
            "question": "下列关于公司经营业绩变化的描述中，哪些准确？",
            "options": {
                "A": "2025 年营业收入较 2024 年实现增长",
                "B": "2025 年研发投入占营业收入比例下降",
            },
            "answer_format": "multi",
        }
        documents = {
            "annual_demo": "无关开头。" * 200 + "\n\n2024 年营业收入为 100 亿元。\n\n2025 年营业收入为 130 亿元。",
        }
        packet = EvidenceBuilder(top_k_per_option=1, chunk_size=80, chunk_overlap=0).build(question, documents)

        prompt = PromptBuilder().build_evidence_prompt(question, packet)

        self.assertIn("【选项A证据】", prompt)
        self.assertIn("2025 年营业收入", prompt)
        self.assertNotIn("无关开头。" * 50, prompt)

    def test_multi_prompt_requires_option_verdict_json(self):
        question = {
            "qid": "ins_a_005",
            "domain": "insurance",
            "question": "下列哪些情形属于免责范围？",
            "options": {
                "A": "酒后驾驶属于免责",
                "B": "无证驾驶属于免责",
                "C": "疾病住院属于免责",
                "D": "等待期内出险属于免责",
            },
            "answer_format": "multi",
        }
        documents = {
            "insurance_1": "# 责任免除\n酒后驾驶、无证驾驶属于责任免除。",
        }
        packet = EvidenceBuilder(top_k_per_option=1, chunk_size=80, chunk_overlap=0).build(question, documents)

        prompt = PromptBuilder().build_evidence_prompt(question, packet)

        self.assertIn('"A": true/false', prompt)
        self.assertIn('"B": true/false', prompt)
        self.assertIn('"answer": "按字母顺序排列"', prompt)
        self.assertIn("多选题必须逐项判断 A/B/C/D", prompt)

    def test_parse_answer_uses_answer_format_for_multi_even_when_type_is_not_multi(self):
        agent = FinancialQAAgent(
            {
                "model": {"name": "qwen-plus", "api_base": "unused", "temperature": 0.0},
                "data": {"processed_pymupdf4llm_dir": "unused"},
                "agent": {"use_retrieval": True},
            },
            llm_client=object(),
        )
        response = LLMResponse(
            content='{"answer":"CA"}',
            usage=TokenUsage(),
            finish_reason="stop",
            model="test",
        )

        answer = agent._parse_answer(response, "multi")

        self.assertEqual(answer, "AC")


if __name__ == "__main__":
    unittest.main()
