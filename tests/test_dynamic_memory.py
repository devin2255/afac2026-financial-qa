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
                "use_structured_facts": False
            }
        }
        self.llm_mock = MagicMock()
        self.agent = FinancialQAAgent(config=self.config, llm_client=self.llm_mock)
        
    def test_dynamic_memory_evaluates_options_sequentially(self):
        question = {
            "qid": "test_001",
            "question": "Which option is correct?",
            "options": {"A": "First", "B": "Second"},
            "answer_format": "mcq",
            "domain": "insurance"
        }
        documents = {"doc1": "Some text"}

        # LLM will be called twice for options, then once for final
        mock_response_A = MagicMock()
        mock_response_A.content = '{"verdict": false, "extracted_fact": "First is wrong"}'
        mock_response_A.usage.prompt_tokens = 10
        mock_response_A.usage.completion_tokens = 10
        
        mock_response_B = MagicMock()
        mock_response_B.content = '{"verdict": true, "extracted_fact": "Second is right"}'
        mock_response_B.usage.prompt_tokens = 10
        mock_response_B.usage.completion_tokens = 10

        mock_response_final = MagicMock()
        mock_response_final.content = '{"answer": "B"}'
        mock_response_final.usage.prompt_tokens = 10
        mock_response_final.usage.completion_tokens = 10

        self.llm_mock.chat.side_effect = [mock_response_A, mock_response_B, mock_response_final]

        token_usage = TokenUsage()
        ans = self.agent._answer_with_dynamic_memory(question, documents, token_usage, None)
        
        self.assertEqual(ans, "B")
        self.assertEqual(self.llm_mock.chat.call_count, 3)
        
        memories = self.agent.memory.working_memory
        self.assertIn("选项 A: First is wrong", memories)
        self.assertIn("选项 B: Second is right", memories)
        
    def test_dynamic_memory_final_prompt(self):
        question = {
            "qid": "test_002",
            "question": "Which options are correct?",
            "options": {"A": "First", "B": "Second"},
            "answer_format": "multi",
            "domain": "insurance"
        }
        documents = {"doc1": "Some text"}

        mock_response_A = MagicMock()
        mock_response_A.content = '{"verdict": true, "extracted_fact": "A is correct"}'
        mock_response_A.usage.prompt_tokens = 10
        mock_response_A.usage.completion_tokens = 10
        
        mock_response_B = MagicMock()
        mock_response_B.content = '{"verdict": true, "extracted_fact": "B is correct"}'
        mock_response_B.usage.prompt_tokens = 10
        mock_response_B.usage.completion_tokens = 10

        mock_response_final = MagicMock()
        mock_response_final.content = '{"answer": "AB"}'
        mock_response_final.usage.prompt_tokens = 10
        mock_response_final.usage.completion_tokens = 10

        self.llm_mock.chat.side_effect = [mock_response_A, mock_response_B, mock_response_final]

        token_usage = TokenUsage()
        ans = self.agent._answer_with_dynamic_memory(question, documents, token_usage, None)
        
        self.assertEqual(ans, "AB")
        self.assertEqual(self.llm_mock.chat.call_count, 3)
        self.assertEqual(token_usage.total_tokens, 60)

if __name__ == '__main__':
    unittest.main()
