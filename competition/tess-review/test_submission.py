"""Protect the Halo entry against split leakage, swapped arms and inflated claims."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from build import HERE, check_split, read_json
from hub import HUB, snapshot
from stride_review_eval import MODEL, REVISION, SEEDS, digest, evaluate
from verify import EVIDENCE, PANEL, TRANSFER, paired_scores, panel_metadata, read, review_budget


class SubmissionTests(unittest.TestCase):
    def test_manifest_matches_every_archived_seed_and_training_recipe(self):
        manifest = yaml.safe_load((HERE.parent / "submission.yaml").read_bytes())
        recipe = yaml.safe_load((HERE / "train.yaml").read_bytes())
        self.assertEqual(manifest["extra"]["model"], recipe["model_name_or_path"])
        self.assertEqual((recipe["model_name_or_path"], recipe["model_revision"]), (MODEL, REVISION))
        self.assertEqual(manifest["result"]["seed"], recipe["seed"])
        result = manifest["result"]
        self.assertEqual(result["repeats"], len(SEEDS))
        scores = read("results.json")
        for point, seed in zip(result["points"], SEEDS, strict=True):
            row = scores["seeds"][str(seed)]
            self.assertEqual(
                (point["baseline"], point["value"]), (row["base"]["roc_area"], row["trained"]["roc_area"])
            )
        for field, arm in (("baseline", "base"), ("value", "trained")):
            self.assertEqual(result[field], scores["mean"][arm]["roc_area"])
        for name in manifest["artifacts"]:
            self.assertTrue((HERE.parents[1] / name).is_file(), name)

    def test_transfer_product_cannot_reuse_a_training_exposure_under_a_new_id(self):
        sources = read_json(HERE / "sources.json")
        transfer = read_json(HERE / "transfer-sources.json")
        check_split(sources, transfer)
        original = sources["stars"][sources["groups"]["train"][0][0]]
        next(iter(transfer["stars"].values()))["products"][1] = original["products"][0]
        with self.assertRaisesRegex(ValueError, "observation"):
            check_split(sources, transfer)

    def test_hub_rejects_mutable_revisions_before_network_access(self):
        with patch.dict(HUB["model"], revision="main"), self.assertRaisesRegex(ValueError, "immutable"):
            snapshot("model", ["adapter_config.json"])

    def test_transfer_results_cannot_replace_primary_panel(self):
        with self.assertRaisesRegex(ValueError, "Changed evaluation panel"):
            panel_metadata(EVIDENCE / "transfer-panel.json", PANEL)

    def test_fixed_budget_replaces_one_planet_without_increasing_recovery(self):
        panel = panel_metadata(EVIDENCE / "transfer-panel.json", TRANSFER)
        scores = paired_scores(
            panel,
            "transfer-43.jsonl.gz",
            read("transfer-runtime.json")["answers"],
            read_json(HERE / "transfer-sources.json")["numerical"],
        )
        for count, yield_count, gained, lost in [
            (20, 17, "view-0117", "view-0125"),
            (25, 20, "view-0136", "view-0048"),
        ]:
            result = review_budget(panel["labels"], scores, count - 5)
            self.assertEqual(
                result,
                {
                    "reviews": count,
                    "with_qwen": yield_count,
                    "numerical": yield_count,
                    "gained": [gained],
                    "lost": [lost],
                },
            )
        for path, key in (("qwen-pick.png", "view-0117"), ("numerical-pick.png", "view-0125")):
            self.assertEqual(digest((HERE / "showcase" / path).read_bytes()), panel["records"][key]["sha256"])

    def test_paired_grading_keeps_labels_out_of_inference_and_uses_per_arm_cutoffs(self):
        def replay(path, adapter, task, seed, model, revision):
            self.assertFalse((path / "manifest.json").exists())
            self.assertEqual(
                json.loads((path / "views.json").read_bytes()),
                [{"case": k, "sha256": v["sha256"]} for k, v in panel["records"].items()],
            )
            self.assertEqual((adapter, task, seed, model, revision), ("paired:weights", "pair", 43, MODEL, REVISION))
            rows = []
            for arm, values in (("base", [-2.0, -1.0]), ("adapter", [0.5, -2.0])):
                for key, value in zip(panel["records"], values, strict=True):
                    rows.append(
                        json.dumps(
                            {"arm": arm, "case": key, **panel["records"][key], "logits": {"A": value - 1, "B": -1}}
                        )
                    )
            (path / "results.jsonl").write_text(chr(10).join(rows))
            return 0.0

        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            panel = {
                "prompt": digest(b"test"),
                "engine": digest((HERE / "vllm_score.py").read_bytes()),
                "records": {},
                "labels": {"one": "A", "two": "B"},
            }
            for name in panel["labels"]:
                panel["records"][name] = {"sha256": digest(name.encode())}
                (dest / (name + ".png")).write_bytes(name.encode())
            (dest / "prompt.txt").write_bytes(b"test")
            (dest / "manifest.json").write_text(json.dumps(panel))
            out = dest / "output.json"
            with patch("stride_review_eval.run_engine", side_effect=replay):
                evaluate(dest, "weights", 43, out, paired=True, cutoffs=read("results.json")["cutoffs"])
            result = read_json(out)
            self.assertEqual(result["roc_area"], {"base": 0.0, "adapter": 1.0})
            self.assertEqual(
                result["accepted"], {"base": {"planet": 1, "binary": 1}, "adapter": {"planet": 1, "binary": 0}}
            )
