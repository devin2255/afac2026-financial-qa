import unittest
from unittest.mock import MagicMock

from src.agent.agent import FinancialQAAgent, TokenUsage
from src.agent.evidence import EvidenceItem, EvidencePacket, OptionEvidence


class CoaLiteFallbackTests(unittest.TestCase):
    def setUp(self):
        self.config = {
            "model": {"max_context_tokens": 1000},
            "agent": {
                "use_dynamic_memory": False,
                "use_retrieval": True,
                "use_structured_facts": False,
                "use_coa_lite_fallback": True,
                "coa_lite_threshold": 3.0,
            },
        }
        self.llm_mock = MagicMock()
        self.agent = FinancialQAAgent(config=self.config, llm_client=self.llm_mock)

    def test_should_use_coa_lite_when_max_score_low(self):
        packet = EvidencePacket(
            qid="test",
            options={
                "A": OptionEvidence(
                    option="A",
                    query="q",
                    items=(EvidenceItem("d1", "c1", 1.5, "text", "", ()),),
                )
            },
        )
        self.assertTrue(self.agent._should_use_coa_lite(packet))

    def test_should_not_use_coa_lite_when_max_score_high(self):
        packet = EvidencePacket(
            qid="test",
            options={
                "A": OptionEvidence(
                    option="A",
                    query="q",
                    items=(EvidenceItem("d1", "c1", 5.0, "text", "", ()),),
                )
            },
        )
        self.assertFalse(self.agent._should_use_coa_lite(packet))

    def test_single_call_falls_back_to_per_option_on_low_score(self):
        question = {
            "qid": "test_001",
            "question": "Which option is correct?",
            "options": {"A": "First", "B": "Second"},
            "answer_format": "mcq",
            "domain": "insurance",
            "doc_ids": ["doc1"],
        }
        documents = {"doc1": "Some text"}
        low_score_packet = EvidencePacket(
            qid="test_001",
            options={
                "A": OptionEvidence(
                    option="A",
                    query="q",
                    items=(EvidenceItem("doc1", "c1", 1.0, "text", "", ()),),
                ),
                "B": OptionEvidence(
                    option="B",
                    query="q",
                    items=(EvidenceItem("doc1", "c2", 1.0, "text", "", ()),),
                ),
            },
        )
        self.agent.evidence_builder.build = MagicMock(return_value=low_score_packet)

        mock_response_a = MagicMock()
        mock_response_a.content = '{"verdict": "不符合题意"}'
        mock_response_a.usage.prompt_tokens = 10
        mock_response_a.usage.completion_tokens = 5

        mock_response_b = MagicMock()
        mock_response_b.content = '{"verdict": "符合题意"}'
        mock_response_b.usage.prompt_tokens = 10
        mock_response_b.usage.completion_tokens = 5

        self.llm_mock.chat.side_effect = [mock_response_a, mock_response_b]

        token_usage = TokenUsage()
        answer, retries = self.agent._answer_single_call(
            question, documents, [], token_usage, None
        )

        self.assertEqual(answer, "B")
        self.assertEqual(retries, 0)
        self.assertEqual(self.llm_mock.chat.call_count, 2)


if __name__ == "__main__":
    unittest.main()
