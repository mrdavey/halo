"""Protect the Halo entry against split leakage, swapped arms and inflated claims."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml
from build import HERE, check_split, read_json
from charts import PROMPT
from hub import HUB, snapshot
from score import check_fresh, main
from stride_review_eval import MODEL, REVISION, SEEDS, digest, evaluate
from verify import EVIDENCE, PANEL, TRANSFER, paired_scores, panel_metadata, read, review_budget, verify_recheck


class SubmissionTests(unittest.TestCase):
    def test_release_pairs_the_public_post_with_the_reviewed_archive(self):
        manifest = yaml.safe_load((HERE.parent / "submission.yaml").read_bytes())
        self.assertEqual(manifest["finetune"]["post"], "https://x.com/daveytea/status/2132270528451002765")
        self.assertEqual(manifest["trajectories"], ["competition/halo-qwen-trajectories.tar.gz"])
        archive = HERE.parent.parent / manifest["trajectories"][0]
        self.assertEqual(
            hashlib.sha256(archive.read_bytes()).hexdigest(),
            "f5678142633c093b8ee3f715ae9b6511af7c4258d881dd785cae7439a0ec5824",
        )

    def test_new_measurements_cannot_be_substituted_for_historical_counts(self):
        runs = read("recheck.json")
        cutoffs = read("results.json")["cutoffs"]
        scores, accepted = verify_recheck(runs, cutoffs)
        self.assertEqual(round(scores["adapter"], 4), 0.9341)
        self.assertEqual(accepted["adapter"], {"planet": 31, "binary": 71})
        runs[-1]["accepted"]["adapter"]["binary"] = read("transfer.json")["all"]["accepted"]["trained"]["binary"]
        with self.assertRaisesRegex(ValueError, "totals"):
            verify_recheck(runs, cutoffs)

    def test_manifest_matches_every_archived_seed_and_training_recipe(self):
        manifest = yaml.safe_load((HERE.parent / "submission.yaml").read_bytes())
        recipe = yaml.safe_load((HERE / "train.yaml").read_bytes())
        self.assertEqual(manifest["extra"]["model"], recipe["model_name_or_path"])
        self.assertEqual((recipe["model_name_or_path"], recipe["model_revision"]), (MODEL, REVISION))
        self.assertEqual(manifest["result"]["seed"], recipe["seed"])
        result = manifest["result"]
        self.assertEqual(result["repeats"], len(SEEDS))
        scores = read("results.json")
        for point, seed in zip(result["points"][: len(SEEDS)], SEEDS, strict=True):
            row = scores["seeds"][str(seed)]
            self.assertEqual(
                (point["baseline"], point["value"]), (row["base"]["roc_area"], row["trained"]["roc_area"])
            )
        for field, arm in (("baseline", "base"), ("value", "trained")):
            self.assertEqual(result[field], scores["mean"][arm]["roc_area"])
        transfer = read("transfer.json")["all"]["accepted"]
        reviews = read("graded.json")["reviews"]
        counts = [(scores["mean"]["base"][k], scores["mean"]["trained"][k]) for k in ("planets", "binaries")]
        counts.extend((transfer["base"][k], transfer["trained"][k]) for k in ("planet", "binary"))
        counts.extend((reviews[n]["logistic"]["count"], reviews[n]["qwen-chart"]["count"]) for n in ("20", "25"))
        self.assertEqual([(p["baseline"], p["value"]) for p in result["points"][len(SEEDS) :]], counts)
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

    def test_fresh_panels_reject_reused_charts_and_prompt_drift(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            data = read("panel.json")
            for source in ("panel.json", "transfer-panel.json"):
                with self.assertRaisesRegex(ValueError, "distinct"):
                    check_fresh(EVIDENCE / source)
            data["records"] = {key: {"sha256": digest(key.encode())} for key in data["labels"]}
            data["records"]["view-0001"] = data["records"]["view-0000"]
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "distinct"):
                check_fresh(manifest)
            data["prompt"] = digest(b"different")
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "prompt"):
                check_fresh(manifest)

    def test_new_seed_and_fresh_manifest_reach_grading_without_changing_frozen_defaults(self):
        def score_blind(path, adapter, task, seed, model, revision):
            self.assertEqual(seed, 99)
            self.assertFalse((path / "manifest.json").exists())
            views = read_json(path / "views.json")
            rows = [json.dumps({**v, "arm": "base", "logits": {"A": -i, "B": -2}}) for i, v in enumerate(views)]
            (path / "results.jsonl").write_text("\n".join(rows))
            return 0.0

        with tempfile.TemporaryDirectory() as directory:
            dest = Path(directory)
            out = dest / "scores.json"
            data = read("panel.json")
            data["labels"] = {"view-2000": "A", "view-2001": "B"}
            data["records"] = {k: {"sha256": digest(k.encode())} for k in data["labels"]}
            for k in data["labels"]:
                (dest / f"{k}.png").write_bytes(k.encode())
            prompt = PROMPT.encode()
            (dest / "prompt.txt").write_bytes(prompt)
            manifest = dest / "manifest.json"
            manifest.write_text(json.dumps(data))
            args = ["score.py", MODEL, "99", "--panel", directory, "--output", str(out)]
            with patch("sys.argv", args), self.assertRaisesRegex(ValueError, "Changed evaluation panel"):
                main()
            with (
                patch("sys.argv", [*args, "--fresh"]),
                patch("stride_review_eval.run_engine", side_effect=score_blind),
            ):
                main()
            result = read_json(out)
            self.assertEqual((result["roc_area"], result["panel"]), (1.0, digest(manifest.read_bytes())))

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
