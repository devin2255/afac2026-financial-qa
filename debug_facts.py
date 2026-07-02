from src.structure.schema import read_jsonl

facts = read_jsonl("output/structured_facts/financial_reports.jsonl")
for f in facts:
    if f["doc_id"] in ["annual_byd_2024_report", "annual_byd_2025_report"] and "研发" in f["metric"]:
        print(f["doc_id"], f["period"], f["metric"], f["value"])