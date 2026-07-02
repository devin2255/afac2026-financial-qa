import tempfile
import unittest
from pathlib import Path

from scripts.make_candidate_submissions import (
    build_candidate,
    count_changed_answers,
    domain_selector,
    multi_selector,
    write_answer_diff,
)


class CandidateSubmissionTests(unittest.TestCase):
    def test_build_candidate_replaces_only_selected_domain(self):
        base = {
            "fc_a_001": {"qid": "fc_a_001", "answer": "A"},
            "fin_a_001": {"qid": "fin_a_001", "answer": "B"},
        }
        challenger = {
            "fc_a_001": {"qid": "fc_a_001", "answer": "AB"},
            "fin_a_001": {"qid": "fin_a_001", "answer": "C"},
        }
        questions = {
            "fc_a_001": {"domain": "financial_contracts", "answer_format": "multi"},
            "fin_a_001": {"domain": "financial_reports", "answer_format": "mcq"},
        }

        candidate = build_candidate(base, challenger, questions, domain_selector({"financial_reports"}))

        self.assertEqual(candidate["fc_a_001"]["answer"], "A")
        self.assertEqual(candidate["fin_a_001"]["answer"], "C")
        self.assertEqual(count_changed_answers(base, candidate), 1)

    def test_multi_selector_targets_only_multi_questions(self):
        questions = {
            "a": {"answer_format": "multi"},
            "b": {"answer_format": "mcq"},
        }

        self.assertTrue(multi_selector()(questions["a"], {}, {}))
        self.assertFalse(multi_selector()(questions["b"], {}, {}))

    def test_write_answer_diff_outputs_changed_rows(self):
        base = {"a": {"answer": "A"}, "b": {"answer": "B"}}
        challenger = {"a": {"answer": "C"}, "b": {"answer": "B"}}
        questions = {"a": {"domain": "research", "answer_format": "mcq"}}

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "diff.csv"
            write_answer_diff(path, base, challenger, questions)
            content = path.read_text(encoding="utf-8")

        self.assertIn("qid,domain,answer_format,base,challenger", content)
        self.assertIn("a,research,mcq,A,C", content)
        self.assertNotIn("b,", content)


if __name__ == "__main__":
    unittest.main()
