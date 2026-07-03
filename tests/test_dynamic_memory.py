import unittest
from unittest.mock import MagicMock
from src.agent.agent import FinancialQAAgent, TokenUsage


class DynamicMemoryTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {"max_context_tokens": 1000},
            "agent": {
                "use_dynamic_memory": True,
                "use_retrieval": True,
                "use_structured_facts": False,
            },
        }
        self.llm_mock = MagicMock()
        self.agent = FinancialQAAgent(config=self.config, llm_client=self.llm_mock)

    def test_per_option_mcq_aggregates_without_final_call(self):
        question = {
            "qid": "test_001",
            "question": "Which option is correct?",
            "options": {"A": "First", "B": "Second"},
            "answer_format": "mcq",
            "domain": "insurance",
            "doc_ids": ["doc1"],
        }
        documents = {"doc1": "Some text"}

        mock_response_a = MagicMock()
        mock_response_a.content = '{"verdict": "不符合题意", "extracted_fact": "First is wrong"}'
        mock_response_a.usage.prompt_tokens = 10
        mock_response_a.usage.completion_tokens = 10

        mock_response_b = MagicMock()
        mock_response_b.content = '{"verdict": "符合题意", "extracted_fact": "Second is right"}'
        mock_response_b.usage.prompt_tokens = 10
        mock_response_b.usage.completion_tokens = 10

        self.llm_mock.chat.side_effect = [mock_response_a, mock_response_b]

        token_usage = TokenUsage()
        ans = self.agent._answer_per_option(question, documents, token_usage, None)

        self.assertEqual(ans, "B")
        self.assertEqual(self.llm_mock.chat.call_count, 2)
        memories = self.agent.memory.working_memory
        self.assertIn("选项 A: First is wrong", memories)
        self.assertIn("选项 B: Second is right", memories)

    def test_per_option_multi_aggregates_verdicts_directly(self):
        question = {
            "qid": "test_002",
            "question": "Which options are correct?",
            "options": {"A": "First", "B": "Second"},
            "answer_format": "multi",
            "domain": "insurance",
            "doc_ids": ["doc1"],
        }
        documents = {"doc1": "Some text"}

        mock_response_a = MagicMock()
        mock_response_a.content = '{"verdict": "符合题意", "extracted_fact": "A is correct"}'
        mock_response_a.usage.prompt_tokens = 10
        mock_response_a.usage.completion_tokens = 10

        mock_response_b = MagicMock()
        mock_response_b.content = '{"verdict": "符合题意", "extracted_fact": "B is correct"}'
        mock_response_b.usage.prompt_tokens = 10
        mock_response_b.usage.completion_tokens = 10

        self.llm_mock.chat.side_effect = [mock_response_a, mock_response_b]

        token_usage = TokenUsage()
        ans = self.agent._answer_per_option(question, documents, token_usage, None)

        self.assertEqual(ans, "AB")
        self.assertEqual(self.llm_mock.chat.call_count, 2)
        self.assertEqual(token_usage.total_tokens, 40)


if __name__ == "__main__":
    unittest.main()
