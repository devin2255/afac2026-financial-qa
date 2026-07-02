import tempfile
import unittest
from pathlib import Path

from src.preprocess.pdf_to_md import collect_pdf_files


class PdfToMarkdownTests(unittest.TestCase):
    def test_collect_pdf_files_includes_uppercase_pdf_suffix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "financial_reports").mkdir()
            lower = root / "financial_reports" / "annual_lower.pdf"
            upper = root / "financial_reports" / "annual_upper.PDF"
            lower.write_bytes(b"%PDF")
            upper.write_bytes(b"%PDF")

            files = collect_pdf_files(root)

            self.assertEqual(files, [lower, upper])


if __name__ == "__main__":
    unittest.main()
