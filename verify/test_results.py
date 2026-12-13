"""Check the public replay, report links and observation records."""

import csv
import re
import unittest
from html.parser import HTMLParser
from pathlib import Path

from replay import auc, read, results

ROOT = Path(__file__).resolve().parents[1]


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.urls = []
        self.ids = set()

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        self.urls.extend(a[name] for name in ("href", "src") if name in a)
        if "id" in a:
            self.ids.add(a["id"])


class ReportTests(unittest.TestCase):
    def test_gain_headlines_use_the_right_denominator_and_exclude_ties(self):
        # A reduction in binaries is different from a reduction in the whole queue.
        counts = results()["197 stars, A planet and B binary retained"]
        before, after = counts["base"], counts["trained"]
        qwen = (ROOT / "qwen/index.html").read_text()
        binaries = 1 - after["B"] / before["B"]
        reviews = 1 - sum(after.values()) / sum(before.values())
        self.assertIn(f"{binaries:.0%} fewer eclipsing binaries", qwen)
        self.assertIn(f"review list by <strong>{reviews:.0%}", qwen)

        # The headline counts strict wins. AUC gives ties half credit.
        def wins(values):
            return sum(p > b for p in values[::2] for b in values[1::2])

        muse = (ROOT / "muse/index.html").read_text()
        for run in read("muse/repeats.json").values():
            increase = wins(run["trained"]) - wins(run["base"])
            self.assertIn(f"{increase} more outright wins", muse)

    def test_report_links_and_anchors_resolve_at_project_subpath(self):
        pages = {}
        for path in ROOT.rglob("*.html"):
            if ".venv" in path.parts:
                continue
            parser = Links()
            parser.feed(path.read_text())
            pages[path] = parser
        for path, page in pages.items():
            for url in page.urls:
                if url.startswith("https://"):
                    self.assertNotIn("blob/codex/", url)
                    self.assertNotIn("tree/codex/", url)
                    if url.startswith("https://github.com/mrdavey/halo/"):
                        ref, _, fragment = url.partition("#")
                        kind, name = ref.split("/halo-showcase-pages", 1)
                        target = (ROOT / name.lstrip("/")).resolve()
                        self.assertTrue(target.is_relative_to(ROOT), url)
                        if kind.endswith("/blob"):
                            self.assertTrue(target.is_file(), url)
                        else:
                            self.assertTrue(
                                kind.endswith("/tree") and target.is_dir(), url
                            )
                            if fragment:
                                guide = (target / "README.md").read_text().lower()
                                self.assertIn("## " + fragment.replace("-", " "), guide)
                    continue
                name, _, fragment = url.partition("#")
                target = (
                    (path.parent / name.partition("?")[0]).resolve() if name else path
                )
                if target.is_dir():
                    target /= "index.html"
                self.assertTrue(
                    target.is_relative_to(ROOT) and target.is_file(), (path, url)
                )
                if fragment:
                    self.assertIn(fragment, pages[target].ids, (path, url))

    def test_pair_ranking_and_ties(self):
        self.assertEqual(auc([1, 0] * 32), 1)
        self.assertEqual(auc([0, 0] * 32), 0.5)
        d = results()
        self.assertEqual(round(d["Muse chart mean AUC"]["trained"], 4), 0.7573)
        self.assertEqual(round(d["Qwen mean AUC"]["trained"], 4), 0.9329)
        self.assertEqual(
            round(d["four-update pilots"]["charts"]["muse"]["trained"], 4), 0.7607
        )
        self.assertEqual(d["four-update pilots"]["numbers"]["muse"]["trained"], 0.5)
        n = d["197 stars, A planet and B binary retained"]
        self.assertEqual(n["base"]["B"] - n["trained"]["B"], 82)
        self.assertEqual((n["base"]["A"], n["trained"]["A"]), (31, 31))
        self.assertEqual(
            d["planet counts"][20],
            {
                "logistic": 17,
                "qwen-chart": 17,
                "trained-muse": 15,
                "trained-inkling": 14,
            },
        )
        self.assertEqual(d["planet counts"][25]["consensus"], 20)

    def test_observer_uses_distinct_scheduling_and_held_out_windows(self):
        q = ROOT / "qwen"
        with (q / "tic-288228837.csv").open() as source:
            dips = list(csv.DictReader(source))
        self.assertEqual(len(dips), 10)
        # The overview chart uses fixed forecast windows, not the later joint timing fit.
        bars = re.findall(
            r'<i style="height:([0-9.]+)%"></i>', (ROOT / "index.html").read_text()
        )
        self.assertEqual(
            bars, [f"{float(row['DET_depth_ppm']) / 80:.3f}" for row in dips]
        )
        self.assertTrue(
            all(
                min(float(x["DET_depth_ppm"]), float(x["SAP_depth_ppm"])) > 0
                for x in dips
            )
        )
        with (q / "tic-288228837-calendar.csv").open() as source:
            planned = list(csv.DictReader(source))
        options = re.findall('data-mid="([^"]+)"', (q / "index.html").read_text())
        self.assertEqual(options, [item["primary_utc"] for item in planned])
        self.assertEqual(len(options), 30)
