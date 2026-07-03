import unittest

from src.rules.insurance_solver import evaluate_insurance_option, solve_insurance_question


class InsuranceSolverTests(unittest.TestCase):
    def test_exclusion_multi_question(self):
        question = {
            "domain": "insurance",
            "answer_format": "multi",
            "question": "下列哪些情形属于相应保险产品的免责范围？",
            "doc_ids": ["1", "2"],
            "options": {
                "A": "产品甲：因酒后驾驶导致事故",
                "B": "产品乙：因疾病住院产生医疗费用",
            },
        }
        documents = {
            "1": "# 产品甲\n\n# 责任免除\n因酒后驾驶导致事故，本公司不承担保险责任。",
            "2": "# 产品乙\n\n# 保险责任\n因疾病住院产生的合理医疗费用，本公司承担保险责任。",
        }

        answer = solve_insurance_question(question, documents)
        self.assertEqual(answer, "A")

    def test_coverage_mcq_question(self):
        question = {
            "domain": "insurance",
            "answer_format": "mcq",
            "question": "以下哪种情形下保险公司需要承担赔偿责任？",
            "doc_ids": ["1"],
            "options": {
                "A": "因酒后驾驶导致事故",
                "B": "因意外车祸导致双目失明",
            },
        }
        documents = {
            "1": (
                "# 责任免除\n因酒后驾驶导致事故，本公司不承担保险责任。\n\n"
                "# 保险责任\n因意外导致双目失明，本公司给付保险金。"
            ),
        }

        answer = solve_insurance_question(question, documents)
        self.assertEqual(answer, "B")

    def test_returns_empty_when_not_fully_resolved(self):
        question = {
            "domain": "insurance",
            "answer_format": "multi",
            "question": "下列哪些情形属于相应保险产品的免责范围？",
            "doc_ids": ["1", "2"],
            "options": {
                "A": "产品甲：因酒后驾驶导致事故",
                "B": "产品乙：未知情形",
            },
        }
        documents = {
            "1": "# 产品甲\n\n# 责任免除\n因酒后驾驶导致事故，本公司不承担保险责任。",
            "2": "# 产品乙\n\n# 责任免除\n一般免责条款。",
        }

        answer = solve_insurance_question(question, documents)
        self.assertEqual(answer, "")

    def test_evaluate_option_exclusion(self):
        question = {
            "domain": "insurance",
            "question": "哪些属于免责范围？",
            "doc_ids": ["1"],
            "options": {"A": "酒后驾驶"},
        }
        documents = {
            "1": "# 责任免除\n酒后驾驶属于责任免除。",
        }
        self.assertTrue(
            evaluate_insurance_option("酒后驾驶", question, documents, mode="exclusion")
        )


if __name__ == "__main__":
    unittest.main()
