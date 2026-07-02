import unittest

from src.structure.research import extract_research_facts


class ResearchStructureTests(unittest.TestCase):
    def test_extracts_year_metric_value_from_report_text(self):
        text = """【page_0004】
韩国寿险银保渠道保费贡献率在2022年达到56%。
2025年金融信创市场规模预计接近2500亿元。
"""

        facts = extract_research_facts("research", "pack2_text01", text)
        keys = {(fact.period, fact.metric, fact.value, fact.unit) for fact in facts}

        self.assertIn(("2022", "银保渠道保费贡献率", "56", "%"), keys)
        self.assertIn(("2025", "金融信创市场规模", "2500", "亿元"), keys)


if __name__ == "__main__":
    unittest.main()
