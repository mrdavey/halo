"""Keep the secondary table and decision queues tied to the archived predictions."""

import csv
import re
import unittest

from comparison import HERE, read, report
from verify import paired_scores


class ComparisonTests(unittest.TestCase):
    def test_public_numbers_follow_held_out_margins_and_matched_intervals(self):
        graded = report()
        self.assertEqual(graded, read("graded.json"))
        self.assertEqual(set(graded["numbers"]), {"gptoss", "qwen-fresh", "gemma", "inkling", "muse", "nemotron"})
        self.assertEqual(set(graded["charts"]), {"qwen-fresh", "gemma", "inkling", "muse"})
        row = graded["reviews"]["25"]["consensus"]
        self.assertEqual((row["count"], len(row["added"]), len(row["lost"])), (20, 2, 2))
        self.assertNotIn("consensus", graded["reviews"]["20"])
        main = (HERE / "showcase/index.html").read_text()
        self.assertIn('href="comparison.html"', main)
        self.assertNotIn('id="scores-numbers"', main)
        page = (HERE / "showcase/comparison.html").read_text()
        for mode in ("numbers", "charts"):
            table = page.split(f'id="scores-{mode}"')[1].split("</table>")[0]
            for key, row in graded[mode].items():
                tr = table.split(f'data-model="{key}"')[1].split("</tr>")[0]
                values = [float(x.replace("−", "-")) for x in re.findall(r"[+−]?\d\.\d{4}", tr)]
                expected = [row["base"], row["trained"], row["delta"], *row["interval"]]
                self.assertEqual(values, [float(f"{x:.4f}") for x in expected])

    def test_review_comparison_preserves_exact_qwen_adapter_and_197_labels(self):
        budget = read("comparison.json")["budget"]
        panel = read("transfer-panel.json")
        self.assertEqual(budget["labels"], panel["labels"])
        qwen = paired_scores(
            panel,
            "transfer-43.jsonl.gz",
            read("transfer-runtime.json")["answers"],
            read("../transfer-sources.json")["numerical"],
        )
        for k, v in [("logistic", "logistic"), ("base-qwen", "base"), ("qwen-chart", "trained")]:
            self.assertEqual(budget["scores"][k], qwen[v])

        def table(filename):
            html = (HERE / "showcase" / filename).read_text()
            return html.split('id="review-budget"')[1].split("</table>")[0]

        main = table("index.html")
        page = table("comparison.html")
        self.assertNotIn("Tuned Muse", main)
        results = read("graded.json")["reviews"]
        for name, k in [
            ("Numerical", "logistic"),
            ("Chart-trained Qwen", "qwen-chart"),
            ("Tuned Muse", "trained-muse"),
            ("Tuned Inkling", "trained-inkling"),
        ]:
            values = re.findall(r"<td>(\d+)</td>", page.split(f">{name}</th>")[1].split("</tr>")[0])
            expected = [results[n][k]["count"] for n in ("20", "25")]
            self.assertEqual(list(map(int, values)), expected)
            if k in ("logistic", "qwen-chart"):
                cells = re.findall(r"<td>(\d+)</td>", main.split(f">{name}</th>")[1].split("</tr>")[0])
                self.assertEqual(list(map(int, cells)), expected)

    def test_schedule_shows_joint_future_fit_without_changing_registered_times(self):
        site = HERE / "showcase"
        page = (site / "index.html").read_text()
        options = re.findall(r'<option value="(\d+)" data-start="([^"]+)" data-end="([^"]+)" data-mid="([^"]+)"', page)
        with (site / "tic-288228837-calendar.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(options), 30)
        self.assertEqual(
            options, [(r["cycle"], r["suggested_start_utc"], r["suggested_end_utc"], r["primary_utc"]) for r in rows]
        )
        with (site / "tic-288228837.csv").open() as f:
            dips = list(csv.DictReader(f))
        self.assertEqual(len(dips), 10)
        self.assertTrue(all(min(float(d["DET_depth_ppm"]), float(d["SAP_depth_ppm"])) > 0 for d in dips))
