import tempfile
import unittest
from pathlib import Path

from src.structure.schema import SourceSpan, StructuredFact, facts_to_jsonl, read_jsonl, write_jsonl


class StructuredFactSchemaTests(unittest.TestCase):
    def test_fact_round_trip_preserves_core_fields(self):
        fact = StructuredFact(
            domain="financial_reports",
            doc_id="annual_byd_2024_report",
            fact_type="financial_metric",
            entity="比亚迪",
            period="2024",
            metric="营业收入",
            value="7771.02",
            unit="亿元",
            source=SourceSpan(
                doc_id="annual_byd_2024_report",
                page=12,
                block_id="annual_byd_2024_report:p0012:b0001",
                text="2024年营业收入7771.02亿元。",
            ),
            metadata={"alias": "营业收入"},
        )

        payload = fact.to_json()

        self.assertEqual(payload["domain"], "financial_reports")
        self.assertEqual(payload["metric"], "营业收入")
        self.assertEqual(payload["value"], "7771.02")
        self.assertEqual(payload["source"]["text"], "2024年营业收入7771.02亿元。")

    def test_jsonl_write_and_read_round_trip(self):
        fact = StructuredFact(
            domain="regulatory",
            doc_id="csrc_0001",
            fact_type="regulatory_article",
            source=SourceSpan(doc_id="csrc_0001", block_id="csrc_0001:p0001:b0001", text="第十条 信息披露应真实。"),
            metadata={"article_no": "第十条"},
        )

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "facts.jsonl"
            write_jsonl([fact], path)
            rows = read_jsonl(path)

        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["metadata"]["article_no"], "第十条")
        self.assertIn("第十条", facts_to_jsonl([fact]))


if __name__ == "__main__":
    unittest.main()
