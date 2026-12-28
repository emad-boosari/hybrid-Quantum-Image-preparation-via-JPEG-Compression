"""Check the reference data and the public API against the experiment code."""
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

from jqpie import JQPIE
from jqpie.analysis import IZ

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments"))
from benchmark import evaluate, identify
from reproduce import REFERENCE, equal, read
from reports import summarize


class TestExperiments(unittest.TestCase):
    def test_histogram_and_gallery_inputs(self):
        from generate_figures import SAMPLES

        hist = read(REFERENCE/"manual_histogram.csv")
        self.assertEqual([int(row["index"]) for row in hist], list(range(64)))
        counts = np.array([int(row["count"]) for row in hist])
        self.assertEqual(counts.sum(), 16599199)
        np.testing.assert_allclose([float(row["probability"]) for row in hist],
                                   counts/counts.sum())
        manifest = read(ROOT/"experiments/dataset_manifest.csv")
        self.assertEqual(len(set(SAMPLES)), 10)
        for name in SAMPLES:
            path = ROOT/"data"/name
            if not name.startswith("misc/") or path.exists():
                self.assertIn(identify(path, name), manifest)

    def test_manifest_and_claims(self):
        manifest = read(ROOT/"experiments/dataset_manifest.csv")
        self.assertEqual(len(manifest), 165)
        names = {row["file"] for row in manifest}
        self.assertEqual(len(names), 165)
        name = "Kodak/kodim01.png"
        self.assertIn(identify(ROOT/"data"/name, name), manifest)
        rows = read(REFERENCE/"per_image.csv")
        self.assertEqual(len(rows), 660)
        for row in rows:
            b, q, nr = (int(row[key]) for key in ("N_B", "N_Q", "N_r"))
            self.assertAlmostEqual(float(row["CR_JPEG"]), b/q)
            self.assertAlmostEqual(float(row["CR_JQPIE"]), 64/2**int(row["r"]))
            self.assertAlmostEqual(float(row["jpeg_nonzero_fraction"]), q/b)
            self.assertAlmostEqual(float(row["jqpie_to_jpeg_nonzero_ratio"]), nr/q)
        self.assertEqual({(row["file"], int(row["r"])) for row in rows},
                         {(name, r) for name in names for r in IZ})
        last = [row for row in rows if row["r"] == "5"]
        self.assertAlmostEqual(np.mean([float(row["fidelity"]) for row in last]), 0.997426, 6)
        dp = np.array([float(row["delta_PSNR"]) for row in last])
        self.assertEqual(np.isfinite(dp).sum(), 164)
        self.assertAlmostEqual(np.nanmean(dp), 2.08, 2)
        self.assertAlmostEqual(np.mean([float(row["delta_SSIM"]) for row in last]), 0.0389, 4)

    def test_compiled_reference(self):
        rows = read(REFERENCE/"compiled.csv")
        for row in rows:
            if row["component"] == "zigzag":
                actual = tuple(int(row[k]) for k in ("single", "cx", "depth"))
                self.assertEqual(actual, IZ[int(row["parameter"])])

    def test_comparison(self):
        self.assertTrue(equal("nan", "nan"))
        self.assertTrue(equal("1", "1.000000001"))
        self.assertFalse(equal("1", "1.00001"))
        self.assertFalse(equal("nan", "0"))

    @unittest.skipUnless(importlib.util.find_spec("jpeglib"), "Install the experiments extra")
    def test_sample(self):
        name = "Kodak/kodim01.png"
        path = ROOT/"data"/name
        with tempfile.TemporaryDirectory() as tmp:
            rows, _, _ = evaluate(path, name, Path(tmp)/"baseline.jpg")
        for row in rows:
            result = JQPIE(path, r=row["r"])
            self.assertEqual(row["CR_JQPIE"], result.compression_ratio)
            self.assertEqual(row["CR_JPEG"], row["N_B"]/row["N_Q"])
            self.assertAlmostEqual(row["JQPIE_PSNR"], result.psnr)
            self.assertAlmostEqual(row["JQPIE_SSIM"], result.ssim)
            self.assertAlmostEqual(row["fidelity"], result.fidelity)
        rows[0].update(delta_PSNR=np.nan, within_tolerance=False, both_nonworse=False)
        stats, minimum = summarize(rows)
        self.assertEqual(stats[0]["delta_PSNR_excluded"], 1)
        self.assertNotEqual(minimum[0]["within_tolerance"], 2)
