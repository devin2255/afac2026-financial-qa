import unittest

from src.structure.regulatory import extract_regulatory_facts


class RegulatoryStructureTests(unittest.TestCase):
    def test_extracts_articles_with_metadata_and_source(self):
        text = """【page_0001】
第一章 总则

第十条 信息披露义务人应当真实、准确、完整地披露信息。

第十一条 发行人不得隐瞒重大事项。
"""

        facts = extract_regulatory_facts("regulatory", "csrc_0001", text)

        self.assertEqual(len(facts), 2)
        self.assertEqual(facts[0].fact_type, "regulatory_article")
        self.assertEqual(facts[0].metadata["article_no"], "第十条")
        self.assertIn("真实、准确、完整", facts[0].source.text)
        self.assertEqual(facts[1].metadata["article_no"], "第十一条")


if __name__ == "__main__":
    unittest.main()
