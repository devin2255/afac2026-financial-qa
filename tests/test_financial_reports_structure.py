import unittest

from src.structure.financial_reports import extract_financial_report_facts


class FinancialReportStructureTests(unittest.TestCase):
    def test_extracts_metric_alias_with_entity_period_and_source(self):
        text = """【page_0012】
# 第三节 管理层讨论与分析
2024年，比亚迪实现营业总收入7771.02亿元，同比增长29.02%。
归属于上市公司股东的净利润402.54亿元。
"""

        facts = extract_financial_report_facts("financial_reports", "annual_byd_2024_report", text)
        revenue = next(fact for fact in facts if fact.metric == "营业收入")

        self.assertEqual(revenue.entity, "比亚迪")
        self.assertEqual(revenue.period, "2024")
        self.assertEqual(revenue.value, "7771.02")
        self.assertEqual(revenue.unit, "亿元")
        self.assertEqual(revenue.source.page, 12)
        self.assertIn("营业总收入", revenue.source.text)

    def test_extracts_cash_flow_metric(self):
        text = """【page_0008】
2023年经营活动产生的现金流量净额为1697.25亿元。
"""

        facts = extract_financial_report_facts("financial_reports", "annual_catl_2023_report", text)
        metrics = {fact.metric for fact in facts}

        self.assertIn("经营活动产生的现金流量净额", metrics)


if __name__ == "__main__":
    unittest.main()
