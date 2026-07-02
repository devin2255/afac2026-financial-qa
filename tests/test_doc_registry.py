import json
import tempfile
import unittest
from pathlib import Path

from src.data.doc_registry import DocumentRegistry
from src.preprocess.pdf_to_md import infer_domain_and_doc_id


class DocumentRegistryTests(unittest.TestCase):
    def test_infers_regulatory_attachment_domain_from_grandparent(self):
        pdf = Path("data/raw_dataset/raw/regulatory/attachments/csrc_0023_att1.pdf")

        domain, doc_id = infer_domain_and_doc_id(pdf)

        self.assertEqual(domain, "regulatory")
        self.assertEqual(doc_id, "csrc_0023_att1")

    def test_finds_raw_text_html_and_pdf_sources_by_doc_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            processed = root / "processed"
            (raw / "regulatory" / "txt").mkdir(parents=True)
            (raw / "regulatory" / "html").mkdir(parents=True)
            (raw / "regulatory" / "attachments").mkdir(parents=True)
            (raw / "regulatory" / "txt" / "strict_v3_017.txt").write_text("反洗钱法", encoding="utf-8")
            (raw / "regulatory" / "html" / "csrc_0271.html").write_text("<h1>监管案例</h1>", encoding="utf-8")
            (raw / "regulatory" / "attachments" / "csrc_0023_att1.pdf").write_bytes(b"%PDF")

            registry = DocumentRegistry(raw_dir=raw, processed_dir=processed)

            self.assertEqual(registry.find("regulatory", "strict_v3_017").kind, "raw_text")
            self.assertEqual(registry.find("regulatory", "csrc_0271").kind, "raw_html")
            self.assertEqual(registry.find("regulatory", "csrc_0023_att1").kind, "raw_pdf")

    def test_reads_processed_markdown_pages_in_order(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            processed = root / "processed"
            doc_dir = processed / "insurance" / "1"
            doc_dir.mkdir(parents=True)
            (doc_dir / "page_0002.md").write_text("第二页", encoding="utf-8")
            (doc_dir / "page_0001.md").write_text("第一页", encoding="utf-8")

            registry = DocumentRegistry(raw_dir=raw, processed_dir=processed)
            source = registry.find("insurance", "1")

            self.assertEqual(source.kind, "processed_markdown")
            self.assertEqual(registry.read_text(source), "第一页\n\n第二页")

    def test_question_coverage_separates_missing_and_unreadable_pdf(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            raw = root / "raw"
            processed = root / "processed"
            (raw / "insurance").mkdir(parents=True)
            (raw / "insurance" / "1.pdf").write_bytes(b"%PDF")
            (processed / "insurance" / "2").mkdir(parents=True)
            (processed / "insurance" / "2" / "page_0001.md").write_text("可读文本", encoding="utf-8")
            questions = [
                {"qid": "q1", "domain": "insurance", "doc_ids": ["1", "2", "404"]},
            ]

            registry = DocumentRegistry(raw_dir=raw, processed_dir=processed)
            coverage = registry.check_question_coverage(questions)

            self.assertEqual(coverage["total_refs"], 3)
            self.assertEqual(coverage["located_refs"], 2)
            self.assertEqual(coverage["readable_refs"], 1)
            self.assertEqual(coverage["missing"], [{"qid": "q1", "domain": "insurance", "doc_id": "404"}])
            self.assertEqual(coverage["unreadable"], [{"qid": "q1", "domain": "insurance", "doc_id": "1"}])


if __name__ == "__main__":
    unittest.main()
