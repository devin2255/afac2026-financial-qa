import re
from src.data.doc_registry import DocumentRegistry

reg = DocumentRegistry("data/raw_dataset/raw", "data/processed_pymupdf4llm")
source = reg.find("financial_reports", "annual_catl_2024_report")
text = reg.read_text(source)

for match in re.finditer(r"每.{0,5}股派发.{0,20}", text):
    print(match.group(0))