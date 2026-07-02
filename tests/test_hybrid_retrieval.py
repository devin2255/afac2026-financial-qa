import unittest

from src.retrieval.hybrid import HybridRetriever, chunk_text, extract_query_terms


class HybridRetrievalTests(unittest.TestCase):
    def test_extract_query_terms_keeps_numbers_years_and_chinese_terms(self):
        terms = extract_query_terms("2025 年营业收入较 2024 年增长 8.47%，第七条适用。")

        self.assertIn("2025", terms)
        self.assertIn("2024", terms)
        self.assertIn("8.47%", terms)
        self.assertIn("营业收入", terms)
        self.assertIn("第七条", terms)

    def test_numeric_and_year_matches_boost_relevant_chunk(self):
        chunks = chunk_text(
            "公司概况\n本页介绍公司历史。\n\n"
            "财务摘要\n2024 年营业收入为 100 亿元。\n\n"
            "经营成果\n2025 年营业收入为 128 亿元，归母净利润增长。",
            doc_id="annual_demo",
            chunk_size=40,
            overlap=0,
        )
        retriever = HybridRetriever(chunks)

        results = retriever.search("2025 年营业收入增长", top_k=1)

        self.assertEqual(results[0].chunk.doc_id, "annual_demo")
        self.assertIn("2025 年营业收入", results[0].chunk.text)

    def test_heading_matches_boost_section_chunk(self):
        chunks = chunk_text(
            "# 第一章 总则\n普通内容。\n\n"
            "# 第四章 责任免除\n因酒后驾驶导致的事故，保险人不承担保险责任。",
            doc_id="insurance_1",
            chunk_size=50,
            overlap=0,
        )
        retriever = HybridRetriever(chunks)

        results = retriever.search("责任免除 酒后驾驶", top_k=1)

        self.assertIn("责任免除", results[0].chunk.heading)
        self.assertIn("酒后驾驶", results[0].chunk.text)

    def test_later_relevant_chunk_beats_first_chunk(self):
        text = "\n\n".join(
            [
                "第一页 公司介绍 " * 8,
                "第二页 风险提示 " * 8,
                "第八十二条 下列事项由股东会以特别决议通过：本章程的修改。",
            ]
        )
        chunks = chunk_text(text, doc_id="csrc_0035_att1", chunk_size=60, overlap=0)
        retriever = HybridRetriever(chunks)

        results = retriever.search("第八十二条 章程 修改 特别决议", top_k=1)

        self.assertIn("第八十二条", results[0].chunk.text)


if __name__ == "__main__":
    unittest.main()
