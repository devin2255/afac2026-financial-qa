import unittest

from src.structure.insurance import extract_insurance_facts


class InsuranceStructureTests(unittest.TestCase):
    def test_extracts_waiting_period_and_death_benefit_clause(self):
        text = """【page_0002】
# 1.1 身故保险金
被保险人身故，我们按保单账户价值给付身故保险金。

# 2.3 等待期
本合同等待期为90日。因意外伤害导致保险事故的，无等待期。
"""

        facts = extract_insurance_facts("insurance", "1", text)
        labels = {fact.metric for fact in facts}

        self.assertIn("身故保险金", labels)
        self.assertIn("等待期", labels)
        waiting = next(fact for fact in facts if fact.metric == "等待期")
        self.assertEqual(waiting.value, "90")
        self.assertEqual(waiting.unit, "日")
        self.assertIn("意外伤害", waiting.source.text)


if __name__ == "__main__":
    unittest.main()
