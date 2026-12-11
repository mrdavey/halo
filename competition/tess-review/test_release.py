import copy
import unittest

from build import HERE, check_split, read_json
from stride_review_eval import evaluate_answers
from verify import verify


class ReleaseTests(unittest.TestCase):
    def test_registered_outputs(self):
        verify()

    def test_monitoring_star_leaking_into_training_is_rejected(self):
        manifest = read_json(HERE / "sources.json")
        check_split(manifest)
        a = manifest["groups"]["train"][0][0]
        b = manifest["groups"]["cal"][0][0]
        manifest["stars"][a]["tic"] = manifest["stars"][b]["tic"]
        with self.assertRaisesRegex(ValueError, "star"):
            check_split(manifest)

    def test_wrong_chart_cannot_be_graded_under_another_id(self):
        records = {"first": {"sha256": "one"}, "second": {"sha256": "two"}}
        labels = {"first": "A", "second": "B"}
        rows = [
            {"arm": "adapter", "case": k, "sha256": v["sha256"], "logits": {"A": 1, "B": 0}}
            for k, v in records.items()
        ]
        self.assertEqual(evaluate_answers(records, labels, rows, "adapter"), 0.5)
        wrong = copy.deepcopy(rows)
        wrong[0]["sha256"] = "two"
        with self.assertRaisesRegex(ValueError, "chart"):
            evaluate_answers(records, labels, wrong, "adapter")
