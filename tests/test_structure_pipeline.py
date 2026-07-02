import tempfile
import unittest
from pathlib import Path

from src.structure.pipeline import build_structured_facts


class FakeRegistry:
    def __init__(self):
        self.reads = []
        self.docs = {
            ("financial_reports", "annual_byd_2024_report"): "【page_0001】\n2024年营业收入7771.02亿元。",
            ("regulatory", "csrc_0001"): "【page_0001】\n第十条 信息披露应真实、准确、完整。",
            ("insurance", "insurance_0001"): "保险责任文本",
        }

    def read_document(self, domain, doc_id):
        self.reads.append((domain, doc_id))
        return self.docs[(domain, doc_id)]


class StructurePipelineTests(unittest.TestCase):
    def test_build_deduplicates_docs_and_skips_unsupported_domains(self):
        registry = FakeRegistry()
        questions = [
            {"domain": "financial_reports", "doc_ids": ["annual_byd_2024_report"]},
            {"domain": "financial_reports", "doc_ids": ["annual_byd_2024_report"]},
            {"domain": "regulatory", "doc_ids": ["csrc_0001"]},
            {"domain": "unknown_domain", "doc_ids": ["unknown_0001"]},
        ]

        facts = build_structured_facts(questions, registry)

        self.assertEqual(registry.reads.count(("financial_reports", "annual_byd_2024_report")), 1)
        self.assertNotIn(("unknown_domain", "unknown_0001"), registry.reads)
        self.assertIn("financial_metric", {fact.fact_type for fact in facts})
        self.assertIn("regulatory_article", {fact.fact_type for fact in facts})


if __name__ == "__main__":
    unittest.main()
