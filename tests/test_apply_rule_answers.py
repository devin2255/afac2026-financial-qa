import unittest

from scripts.apply_rule_answers import apply_contract_rules, apply_insurance_rules


class ApplyRuleAnswersTests(unittest.TestCase):
    def test_apply_contract_rules_only_confirms_when_llm_agrees(self):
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

        updated, confirmed = apply_contract_rules(results, questions, facts)

        self.assertEqual(updated["fc_a_001"]["answer"], "D")
        self.assertNotIn("rule_source", updated["fc_a_001"])
        self.assertEqual(updated["fc_a_002"]["answer"], "B")
        self.assertEqual(confirmed, 0)

    def test_apply_contract_rules_tags_agreement(self):
        results = {"fc_a_001": {"qid": "fc_a_001", "answer": "A"}}
        questions = {
            "fc_a_001": {
                "domain": "financial_contracts",
                "answer_format": "multi",
                "doc_ids": ["text01"],
                "options": {"A": "第一份文档的发行人名称为甲公司"},
            },
        }
        facts = [
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "发行人", "value": "甲公司"},
        ]

        updated, confirmed = apply_contract_rules(results, questions, facts)

        self.assertEqual(updated["fc_a_001"]["answer"], "A")
        self.assertEqual(updated["fc_a_001"]["rule_source"], "financial_contracts")
        self.assertEqual(confirmed, 1)

    def test_apply_insurance_rules_overrides_when_solved(self):
        results = {"ins_test": {"qid": "ins_test", "answer": "ABCD"}}
        questions = {
            "ins_test": {
                "domain": "insurance",
                "answer_format": "multi",
                "question": "下列哪些情形属于相应保险产品的免责范围？",
                "doc_ids": ["1", "2"],
                "options": {
                    "A": "产品甲：因酒后驾驶导致事故",
                    "B": "产品乙：因疾病住院产生医疗费用",
                },
            },
        }
        documents_by_qid = {
            "ins_test": {
                "1": "# 产品甲\n\n# 责任免除\n因酒后驾驶导致事故，本公司不承担保险责任。",
                "2": "# 产品乙\n\n# 保险责任\n因疾病住院产生的合理医疗费用，本公司承担保险责任。",
            }
        }

        updated, changed = apply_insurance_rules(
            results,
            questions,
            config={"data": {}},
            documents_by_qid=documents_by_qid,
        )

        self.assertEqual(updated["ins_test"]["answer"], "A")
        self.assertEqual(updated["ins_test"]["rule_source"], "insurance")
        self.assertEqual(changed, 1)


if __name__ == "__main__":
    unittest.main()
