import unittest

from scripts.apply_rule_answers import apply_contract_rules


class ApplyRuleAnswersTests(unittest.TestCase):
    def test_apply_contract_rules_overrides_only_solved_questions(self):
        results = {
            "fc_a_001": {"qid": "fc_a_001", "answer": "D"},
            "fc_a_002": {"qid": "fc_a_002", "answer": "B"},
        }
        questions = {
            "fc_a_001": {
                "domain": "financial_contracts",
                "answer_format": "multi",
                "doc_ids": ["text01"],
                "options": {"A": "第一份文档的发行人名称为甲公司"},
            },
            "fc_a_002": {
                "domain": "financial_contracts",
                "answer_format": "multi",
                "doc_ids": ["text02"],
                "options": {"A": "第一份文档存在特殊回售安排"},
            },
        }
        facts = [
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "发行人", "value": "甲公司"},
        ]

        updated, changed = apply_contract_rules(results, questions, facts)

        self.assertEqual(updated["fc_a_001"]["answer"], "A")
        self.assertEqual(updated["fc_a_001"]["rule_source"], "financial_contracts")
        self.assertEqual(updated["fc_a_002"]["answer"], "B")
        self.assertEqual(changed, 1)


if __name__ == "__main__":
    unittest.main()
