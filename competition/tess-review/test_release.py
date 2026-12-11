import copy
import io
import unittest

import numpy as np
from astropy.io import fits
from build import HERE, check_split, read_json, read_visit
from stride_review_eval import evaluate_answers
from verify import verify


class ReleaseTests(unittest.TestCase):
    def test_fits_measurements_retain_sector_for_two_visit_chart(self):
        time = np.arange(6000) / 720
        flux = 10000 + np.random.default_rng(42).normal(size=len(time))
        primary = fits.PrimaryHDU()
        primary.header["TICID"] = 123
        primary.header["SECTOR"] = 45
        columns = [
            fits.Column(name=name, format="D", array=array)
            for name, array in (("TIME", time), ("PDCSAP_FLUX", flux), ("SAP_FLUX", flux))
        ]
        columns.append(fits.Column(name="QUALITY", format="J", array=np.zeros(len(time), dtype=int)))
        stream = io.BytesIO()
        fits.HDUList([primary, fits.BinTableHDU.from_columns(columns)]).writeto(stream)
        visit = read_visit(stream.getvalue(), {"sector": 45}, {"tic": "123", "period": 2, "epoch": 1, "width": 0.1})
        self.assertEqual(visit["sector"], 45)
        self.assertGreater(len(visit["events"]), 0)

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


class ShowcaseTests(unittest.TestCase):
    def test_interactive_dips_match_downloadable_measurements(self):
        import csv  # noqa: PLC0415
        from html.parser import HTMLParser  # noqa: PLC0415

        class Events(HTMLParser):
            def __init__(self):
                super().__init__()
                self.values = []

            def handle_starttag(self, tag, attrs):
                row = dict(attrs)
                if tag == "button" and "data-time" in row:
                    self.values.append((row["aria-label"], row["data-time"], row["data-depth"], row["data-sap"]))

        page = HERE / "showcase"
        parser = Events()
        parser.feed((page / "index.html").read_text())
        with (page / "tic-288228837.csv").open() as stream:
            expected = [
                ("Dip " + row["event"], row["predicted_BTJD_TDB"], row["DET_depth_ppm"], row["SAP_depth_ppm"])
                for row in csv.DictReader(stream)
            ]
        self.assertEqual(len(expected), 10)
        self.assertEqual(parser.values, expected)
