import unittest

from src.rules.contract_solver import ContractFactTable, solve_contract_question


class ContractRuleSolverTests(unittest.TestCase):
    def test_solves_issue_terms_when_all_options_are_supported(self):
        facts = [
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "发行人", "value": "广东省广晟控股集团有限公司"},
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "发行金额", "value": "不超过10亿元（含10亿元）"},
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "主体信用评级", "value": "AAA/-"},
            {"domain": "financial_contracts", "doc_id": "text02", "metric": "发行金额", "value": "不超过5亿元"},
            {"domain": "financial_contracts", "doc_id": "text02", "metric": "主体信用评级", "value": "AAA/AAA"},
            {"domain": "financial_contracts", "doc_id": "text02", "metric": "受托管理人", "value": "中信证券股份有限公司"},
        ]
        question = {
            "domain": "financial_contracts",
            "answer_format": "multi",
            "doc_ids": ["text01", "text02"],
            "options": {
                "A": "第一份文档的发行人名称为广东省广晟控股集团有限公司",
                "B": "第二份文档的发行金额上限低于第一份文档",
                "C": "两份文档的主体信用评级均为 AAA",
                "D": "第二份文档明确指定国信证券股份有限公司为受托管理人",
            },
        }

        answer = solve_contract_question(question, ContractFactTable.from_rows(facts))

        self.assertEqual(answer, "ABC")

    def test_returns_empty_when_any_option_is_unknown(self):
        facts = [
            {"domain": "financial_contracts", "doc_id": "text01", "metric": "发行人", "value": "甲公司"},
        ]
        question = {
            "domain": "financial_contracts",
            "answer_format": "multi",
            "doc_ids": ["text01"],
            "options": {
                "A": "第一份文档的发行人名称为甲公司",
                "B": "第一份文档存在特殊回售安排",
            },
        }

        answer = solve_contract_question(question, ContractFactTable.from_rows(facts))

        self.assertEqual(answer, "")

    def test_solves_mcq_when_exactly_one_option_is_true(self):
        facts = [
            {"domain": "financial_contracts", "doc_id": "text02", "metric": "发行金额", "value": "不超过20亿元"},
            {"domain": "financial_contracts", "doc_id": "text02", "metric": "主体信用评级", "value": "AA+/AAA"},
        ]
        question = {
            "domain": "financial_contracts",
            "answer_format": "mcq",
            "doc_ids": ["text02"],
            "options": {
                "A": "文档 fc_text_002 显示本期债券发行金额为 10 亿元",
                "B": "文档 fc_text_002 的主体信用评级为 AAA 级",
                "C": "文档 fc_text_002 的主体信用评级为 AA+ 级",
                "D": "文档 fc_text_002 的发行金额上限为 30 亿元",
            },
        }

        answer = solve_contract_question(question, ContractFactTable.from_rows(facts))

        self.assertEqual(answer, "C")

    def test_securities_company_category_is_not_treated_as_company_name(self):
        facts = [
            {"domain": "financial_contracts", "doc_id": "text14", "metric": "发行人", "value": "西部证券股份有限公司"},
        ]
        question = {
            "domain": "financial_contracts",
            "answer_format": "multi",
            "doc_ids": ["text01", "text14"],
            "options": {"D": "第二份文档的发行人属于证券公司类别"},
        }

        verdict = solve_contract_question(question, ContractFactTable.from_rows(facts))

        self.assertEqual(verdict, "D")


if __name__ == "__main__":
    unittest.main()
