import unittest

from src.structure.financial_contracts import extract_financial_contract_facts


class FinancialContractStructureTests(unittest.TestCase):
    def test_extracts_table_terms_for_bond_summary(self):
        text = """【page_0001】
|本期债券发行金额|不超过10亿元（含10亿元）|
|---|---|
|发行人|广东省广晟控股集团有限公司|
|主体信用评级/债项信用评级|AAA/-|
|受托管理人|国信证券股份有限公司|
"""

        facts = extract_financial_contract_facts("financial_contracts", "text01", text)
        facts_by_metric = {fact.metric: fact for fact in facts}

        self.assertEqual(facts_by_metric["发行人"].value, "广东省广晟控股集团有限公司")
        self.assertEqual(facts_by_metric["发行金额"].value, "不超过10亿元（含10亿元）")
        self.assertEqual(facts_by_metric["主体信用评级"].value, "AAA/-")
        self.assertEqual(facts_by_metric["受托管理人"].value, "国信证券股份有限公司")

    def test_extracts_inline_terms_from_dense_summary_line(self):
        text = """【page_0001】
发行人：深圳市融资租赁（集团）有限公司 牵头主承销商：国信证券股份有限公司 受托管理人：国信证券股份有限公司 发行金额：不超过5亿元（含） 信用评级结果：主体评级AA+/无债项评级
"""

        facts = extract_financial_contract_facts("financial_contracts", "text02", text)
        facts_by_metric = {fact.metric: fact for fact in facts}

        self.assertEqual(facts_by_metric["发行人"].value, "深圳市融资租赁（集团）有限公司")
        self.assertEqual(facts_by_metric["发行金额"].value, "不超过5亿元（含）")
        self.assertEqual(facts_by_metric["主体信用评级"].value, "主体评级AA+/无债项评级")
        self.assertEqual(facts_by_metric["受托管理人"].value, "国信证券股份有限公司")


if __name__ == "__main__":
    unittest.main()
