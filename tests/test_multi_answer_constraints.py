import unittest

from src.agent.agent import FinancialQAAgent, PromptBuilder
from src.utils.llm_client import LLMResponse, TokenUsage


class MultiAnswerConstraintTests(unittest.TestCase):
    def make_agent(self):
        return FinancialQAAgent(
            {
                "model": {"name": "qwen-plus", "api_base": "unused", "temperature": 0.0},
                "data": {"processed_pymupdf4llm_dir": "unused", "raw_dir": "unused"},
                "agent": {"use_retrieval": False, "use_structured_facts": False},
            },
            llm_client=object(),
        )

    def test_multi_json_boolean_verdicts_override_inconsistent_answer_field(self):
        agent = self.make_agent()
        response = LLMResponse(
            content='{"A": true, "B": false, "C": true, "D": false, "answer": "ABCD"}',
            usage=TokenUsage(),
            finish_reason="stop",
            model="test",
        )

        answer = agent._parse_answer(response, "multi")

        self.assertEqual(answer, "AC")

    def test_multi_prompt_treats_missing_direct_evidence_as_false(self):
        question = {
            "qid": "fc_a_001",
            "domain": "financial_contracts",
            "question": "哪些描述准确？",
            "options": {"A": "发行人为甲公司", "B": "主体评级 AAA"},
            "answer_format": "multi",
        }

        prompt = PromptBuilder().build_evidence_prompt(
            question,
            evidence_packet=type(
                "Packet",
                (),
                {"to_context": lambda self: "题目证据包：fc_a_001"},
            )(),
        )

        self.assertIn("没有直接证据支持的选项必须判为 false", prompt)
        self.assertIn("不要为了避免漏选而选择全部选项", prompt)


if __name__ == "__main__":
    unittest.main()
