import unittest

from src.structure.document_blocks import split_document_blocks


class DocumentBlockTests(unittest.TestCase):
    def test_split_preserves_page_and_heading_context(self):
        text = """【page_0001】
# 第一节 主要会计数据
营业收入 100 亿元

净利润 10 亿元

【page_0002】
经营现金流 8 亿元
"""

        blocks = split_document_blocks("financial_reports", "annual_demo_2024_report", text)

        self.assertEqual(blocks[0].page, 1)
        self.assertEqual(blocks[0].heading, "第一节 主要会计数据")
        self.assertIn("营业收入", blocks[0].text)
        self.assertEqual(blocks[-1].page, 2)
        self.assertTrue(blocks[-1].block_id.startswith("annual_demo_2024_report:p0002:"))

    def test_regulatory_article_heading_becomes_article_block(self):
        text = """【page_0003】
第一章 总则

第十条 信息披露义务人应当真实、准确、完整地披露信息。
不得有虚假记载。
"""

        blocks = split_document_blocks("regulatory", "csrc_0001", text)

        article_blocks = [block for block in blocks if block.kind == "article"]
        self.assertEqual(len(article_blocks), 1)
        self.assertEqual(article_blocks[0].heading, "第十条")
        self.assertIn("不得有虚假记载", article_blocks[0].text)
        self.assertEqual(article_blocks[0].page, 3)


if __name__ == "__main__":
    unittest.main()
