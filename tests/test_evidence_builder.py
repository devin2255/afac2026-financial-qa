import unittest

from src.agent.evidence import EvidenceBuilder


class EvidenceBuilderTests(unittest.TestCase):
    def test_builds_separate_query_for_each_option(self):
        question = {
            "qid": "fin_a_001",
            "domain": "financial_reports",
            "question": "哪些描述准确？",
            "options": {
                "A": "2025 年营业收入较 2024 年增长",
                "B": "2025 年归母净利润下降",
            },
        }
        documents = {
            "annual_demo": "2024 年营业收入为 100 亿元。\n\n2025 年营业收入为 120 亿元。",
        }

        packet = EvidenceBuilder(top_k_per_option=1).build(question, documents)

        self.assertIn("营业收入", packet.options["A"].query)
        self.assertIn("归母净利润", packet.options["B"].query)
        self.assertNotEqual(packet.options["A"].query, packet.options["B"].query)

    def test_preserves_doc_chunk_score_and_text(self):
        question = {
            "qid": "reg_a_014",
            "domain": "regulatory",
            "question": "哪些描述正确？",
            "options": {"A": "股东大会有权审议批准董事会报告"},
        }
        documents = {
            "csrc_0035_att1": "第八十一条 股东会行使下列职权：审议批准董事会的报告。",
        }

        packet = EvidenceBuilder(top_k_per_option=1).build(question, documents)
        item = packet.options["A"].items[0]

        self.assertEqual(item.doc_id, "csrc_0035_att1")
        self.assertTrue(item.chunk_id.startswith("csrc_0035_att1#"))
        self.assertGreater(item.score, 0)
        self.assertIn("审议批准董事会", item.text)

    def test_deduplicates_repeated_chunks_in_context(self):
        question = {
            "qid": "ins_a_005",
            "domain": "insurance",
            "question": "哪些属于免责范围？",
            "options": {
                "A": "酒后驾驶属于责任免除",
                "B": "无证驾驶属于责任免除",
            },
        }
        documents = {
            "insurance_1": "# 责任免除\n因酒后驾驶、无证驾驶导致事故，本公司不承担保险责任。",
        }

        packet = EvidenceBuilder(top_k_per_option=2).build(question, documents)
        context = packet.to_context()

        self.assertEqual(context.count("insurance_1#0000"), 1)
        self.assertIn("选项A证据", context)
        self.assertIn("选项B证据", context)


if __name__ == "__main__":
    unittest.main()
