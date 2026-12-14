"""Regression checks for model selection, score provenance and split isolation."""

import hashlib
import json
import re
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from build import check_split, read_json
from comparison import area, read, release_charts, report
from inputs import HERE, HUB, MODEL, REVISION, numerical, panel, remote, sha
from score import answer_position
from train import prepare


class MuseTests(unittest.TestCase):
    def test_release_pairs_the_public_post_with_the_reviewed_archive(self):
        manifest = yaml.safe_load((HERE.parent / "submission.yaml").read_bytes())
        self.assertEqual(manifest["finetune"]["post"], "https://x.com/daveytea/status/2132270603185123447")
        self.assertEqual(manifest["trajectories"], ["competition/halo-muse-trajectories.tar.gz"])
        archive = HERE.parent.parent / manifest["trajectories"][0]
        self.assertEqual(
            hashlib.sha256(archive.read_bytes()).hexdigest(),
            "e6e45ed7eb256d3a7db4cff2ead49b77bbcbaf8bb347cbaa7b8915e2626b8aa4",
        )

    def test_replay_matches_measured_manifest_including_regression_and_native_ties(self):
        rec = report()
        self.assertEqual(rec, read("graded.json"))
        run = yaml.safe_load((HERE.parent / "submission.yaml").read_text())
        self.assertEqual(run["result"]["repeats"], 3)
        evidence = read("chart-repeats.json")
        self.assertEqual(evidence["panel_sha256"], sha(HERE / "evidence/panel.json"))
        self.assertEqual(evidence["scorer_sha256"], sha(HERE / "score.py"))
        self.assertEqual(evidence["base_revision"], REVISION)
        self.assertEqual(evidence["adapter_sha256"], read("training.json")["adapter_sha256"])
        for seed, point in zip((43, 44, 45), run["result"]["points"][:3], strict=True):
            measured = {x["arm"]: x["roc_auc"] for x in evidence["runs"] if x["seed"] == seed}
            self.assertEqual((point["baseline"], point["value"]), (measured["base"], measured["trained"]))
        for point, mode in zip(run["result"]["points"][3:6], ("charts", "numbers", "fp32"), strict=True):
            r = rec[mode]["muse"]
            self.assertEqual((point["baseline"], point["value"]), (r["base"], r["trained"]))
        for point, budget in zip(run["result"]["points"][6:], ("20", "25"), strict=True):
            r = rec["reviews"][budget]
            self.assertEqual(
                (point["baseline"], point["value"]), (r["base-muse"]["count"], r["trained-muse"]["count"])
            )
        self.assertEqual(set(read("comparison.json")["numbers"]["muse"]["margins"]["trained"].values()), {0})
        self.assertEqual(run["result"]["value"], rec["release_charts"]["trained"])
        self.assertEqual(run["result"]["baseline"], rec["release_charts"]["base"])
        self.assertEqual(run["extra"]["model"], MODEL)

    def test_duplicate_process_or_changed_margin_cannot_stand_in_for_a_repeat(self):
        labels = read("panel.json")["labels"]
        ev = read("chart-repeats.json")
        ev["runs"][-1] = ev["runs"][1]
        with self.assertRaisesRegex(ValueError, "duplicate"):
            release_charts(ev, labels, None, None)
        ev = read("chart-repeats.json")
        ev["runs"][0]["margins"]["view-0000"] = 10
        with self.assertRaisesRegex(ValueError, "margins"):
            release_charts(ev, labels, None, None)

    def test_matrix_has_every_cell_in_archived_pair_order(self):
        data = read("comparison.json")
        html = (HERE / "showcase/index.html").read_text()
        matrix = json.loads(re.search(r'<script id="rankings" type="application/json">(.*?)</script>', html)[1])
        for mode in ("charts", "numbers"):
            self.assertEqual(data[mode]["muse"]["base_revision"], REVISION)
            for arm in ("base", "trained"):
                margins = (
                    data[mode]["muse"]["margins"][arm]
                    if mode == "numbers"
                    else next(r["margins"] for r in read("chart-repeats.json")["runs"] if r["arm"] == arm)
                )
                for i, name in enumerate(("planets", "binaries")):
                    self.assertEqual(matrix[mode][arm][name], [margins[p[i]] for p in data["pairs"]])

    def test_first_displayed_pair_keeps_its_images_labels_and_tied_base_margin(self):
        data = read("comparison.json")
        frozen = read("panel.json")
        scores = {r["arm"]: r["margins"] for r in read("chart-repeats.json")["runs"]}
        for key, (kind, label, margin) in zip(
            data["pairs"][0], (("planet", "A", -1), ("binary", "B", -1.125)), strict=True
        ):
            self.assertEqual(sha(HERE / "showcase" / f"example-{kind}.png"), frozen["records"][key]["sha256"])
            self.assertEqual(frozen["labels"][key], label)
            self.assertEqual((scores["base"][key], scores["trained"][key]), (-1, margin))

    def test_transfer_does_not_allow_mixed_stars(self):
        src = read_json(HERE / "sources.json")
        check_split(src)
        train = src["groups"]["train"][0][0]
        test = src["groups"]["evaluation"][0][0]
        src["stars"][test]["tic"] = src["stars"][train]["tic"]
        with self.assertRaisesRegex(ValueError, "star"):
            check_split(src)

    def test_missing_cases_and_nonfinite_scores_are_not_ties(self):
        for invalid in ({"p": 1}, {"p": float("nan"), "b": 2}):
            with self.assertRaises(ValueError):
                area({"p": "A", "b": "B"}, invalid)

    def test_trim_the_answer_and_shared_suffix_before_inference(self):
        class Letters:
            @staticmethod
            def decode(ids):
                return chr(ids[0])

        self.assertEqual(answer_position([8, 3, 65, 7], [8, 3, 66, 7], Letters()), (2, [65, 66]))
        with self.assertRaises(ValueError):
            answer_position([8, 3, 65, 7], [7, 3, 66, 7], Letters())
        with self.assertRaises(ValueError):
            answer_position([8, 66, 7], [8, 65, 7], Letters())

    def test_untrusted_evaluation_and_training_inputs_cannot_replace_frozen_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "manifest"):
                panel(root)
            (root / "train.jsonl").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Changed"):
                prepare(root, root / "train.jsonl")
            with self.assertRaisesRegex(ValueError, "Changed"):
                numerical("numbers.jsonl", root / "train.jsonl")
            self.assertFalse((root / "config.yaml").exists())

    def test_public_snapshots_cannot_drift_with_head(self):
        with patch.dict(HUB["dataset"], revision="main"), self.assertRaisesRegex(ValueError, "revision"):
            remote("dataset", ["train.jsonl"])
