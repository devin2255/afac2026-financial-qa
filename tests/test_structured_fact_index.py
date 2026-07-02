import tempfile
import unittest
from pathlib import Path

from src.structure.fact_index import StructuredFactIndex


class StructuredFactIndexTests(unittest.TestCase):
    def test_search_filters_by_domain_doc_ids_and_scores_question_terms(self):
        rows = [
            '{"domain":"financial_reports","doc_id":"annual_byd_2024_report","fact_type":"financial_metric","entity":"比亚迪","period":"2024","metric":"营业收入","value":"7771.02","unit":"亿元","source":{"doc_id":"annual_byd_2024_report","text":"营业收入7771.02亿元"},"metadata":{}}\n',
            '{"domain":"financial_reports","doc_id":"annual_byd_2024_report","fact_type":"financial_metric","entity":"比亚迪","period":"2024","metric":"研发费用","value":"542","unit":"亿元","source":{"doc_id":"annual_byd_2024_report","text":"研发投入542亿元"},"metadata":{}}\n',
            '{"domain":"regulatory","doc_id":"csrc_0001","fact_type":"regulatory_article","source":{"doc_id":"csrc_0001","text":"第十条 信息披露应真实。"},"metadata":{"article_no":"第十条"}}\n',
        ]

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "all.jsonl"
            path.write_text("".join(rows), encoding="utf-8")
            index = StructuredFactIndex.from_jsonl(path)

        results = index.search(
            {
                "domain": "financial_reports",
                "doc_ids": ["annual_byd_2024_report"],
                "question": "比亚迪2024年营业收入是多少？",
                "options": {"A": "营业收入7771.02亿元", "B": "研发费用542亿元"},
            },
            top_k=2,
        )

        self.assertEqual(results[0].metric, "营业收入")
        self.assertEqual(results[0].value, "7771.02")
        self.assertTrue(all(item.domain == "financial_reports" for item in results))


if __name__ == "__main__":
    unittest.main()
