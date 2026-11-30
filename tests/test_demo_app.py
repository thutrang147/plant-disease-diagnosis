"""Headless smoke test of the Streamlit demo (streamlit.testing)."""

import os
import hashlib
from io import BytesIO
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
try:
    from streamlit.testing.v1 import AppTest
except ImportError:  # Allow other checks to run when UI dependencies are not installed.
    AppTest = None


@unittest.skipIf(AppTest is None, "streamlit not installed (pip install -r requirements.txt)")
class DemoAppTest(unittest.TestCase):
    def fixture_app(self, folder):
        records = []
        for key in ["resnet18_lab", "resnet18_geometric_mixed"]:
            path = Path(folder) / f"{key}.pt"
            path.write_bytes(key.encode())
            records.append({"key": key, "local_path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        return records

    def photo_bytes(self):
        photo = BytesIO()
        Image.new("RGB", (320, 240), (40, 140, 60)).save(photo, format="JPEG")
        photo.seek(0)
        return photo

    def test_app_renders_without_exception(self):
        at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
        self.assertEqual([e.message for e in at.exception], [])
        self.assertTrue(at.title)
        self.assertEqual([tab.label for tab in at.tabs], ["Try a photo", "Research findings"])

    @unittest.skipUnless(os.environ.get("DEMO_SMOKE") == "1" and (ROOT / "models/resnet18_lab_best.pt").exists(),
                         "set DEMO_SMOKE=1 with checkpoints downloaded (loads test images from Hugging Face)")
    def test_example_prediction_and_gradcam(self):
        at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=600).run()
        at.radio[0].set_value("Example from the project's test sets").run()
        at.toggle[0].set_value(True).run()
        self.assertEqual([e.message for e in at.exception], [])
        self.assertIn("Grad-CAM class", [s.label for s in at.selectbox])

    def test_findings_render_without_checkpoints(self):
        with patch("src.inference.registry", return_value=[]):
            at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
        self.assertFalse(at.exception)
        self.assertIn("Research findings", [tab.label for tab in at.tabs])
        self.assertTrue(any("without checkpoints" in item.value for item in at.info))
        self.assertIn("Lab rehearsal protects laboratory performance", [s.value for s in at.subheader])

    def test_uploaded_photo_produces_comparison_cards_and_explanation(self):
        with tempfile.TemporaryDirectory() as folder:
            records = self.fixture_app(folder)
            with patch("src.inference.registry", return_value=records), \
                 patch("src.inference.load_checkpoint", return_value=(object(), None, {"architecture": "resnet18"})), \
                 patch("src.inference.predict", return_value=np.array([0.1, 0.6, 0.1, 0.1, 0.1])), \
                 patch("src.inference.grad_cam", return_value=np.zeros((224, 224))), \
                 patch("src.inference.overlay", return_value=Image.new("RGB", (224, 224))), \
                 patch("streamlit.file_uploader", return_value=self.photo_bytes()):
                at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
                self.assertFalse(at.exception)
                table = next(d.value for d in at.dataframe if "Checkpoint" in d.value.columns)
                self.assertEqual(len(table), 2)
                self.assertTrue(table.Prediction.eq("Early Blight").all())
                self.assertTrue(table.Status.eq("Verified").all())
                at.toggle[0].set_value(True).run()
                self.assertFalse(at.exception)
                self.assertIn("Grad-CAM class", [s.label for s in at.selectbox])

    def test_replaced_checkpoint_is_reverified_and_other_model_stays_available(self):
        with tempfile.TemporaryDirectory() as folder:
            records = self.fixture_app(folder)
            with patch("src.inference.registry", return_value=records), \
                 patch("src.inference.load_checkpoint", return_value=(object(), None, {"architecture": "resnet18"})), \
                 patch("src.inference.predict", return_value=np.array([0.1, 0.6, 0.1, 0.1, 0.1])), \
                 patch("streamlit.file_uploader", return_value=self.photo_bytes()):
                at = AppTest.from_file(str(ROOT / "app/streamlit_app.py"), default_timeout=120).run()
                self.assertFalse(at.exception)
                Path(records[0]["local_path"]).write_bytes(b"changed checkpoint after first render")
                at.run()
                self.assertFalse(at.exception)
                self.assertTrue(any("SHA-256" in e.value for e in at.error))
                table = next(d.value for d in at.dataframe if "Checkpoint" in d.value.columns)
                self.assertEqual(table.Status.eq("Verified").sum(), 1)
                self.assertEqual(table.Prediction.eq("Unavailable").sum(), 1)

    def test_findings_and_charts_reconcile_with_saved_sources(self):
        from app.components import agreement, result_card
        from app.findings import load_tables, gap_chart, external_chart, controlled_chart
        tables = load_tables(ROOT)
        self.assertEqual(len(tables["gap"]), 8)
        self.assertEqual(set(tables["gap"].evaluation), {"Lab Test", "Field Dev"})
        self.assertEqual(len(tables["external"]), 4)
        self.assertTrue(tables["external"].n.eq(486).all())
        raw = pd.read_csv(ROOT / "data/results/notebook15_lab_retention/lab_retention_by_checkpoint.csv")
        for condition, label in [("field_only", "Field-only"), ("mixed", "Mixed")]:
            values = raw[(raw.condition == condition) & (raw.partition == "lab_test")].macro_f1
            actual = tables["controlled"].query("evaluation == 'Lab Test' and condition == @label").iloc[0]
            self.assertAlmostEqual(actual.macro_f1, values.mean())
            self.assertAlmostEqual(actual.run_sd, values.std())
        for chart in [gap_chart(tables["gap"]), external_chart(tables["external"]), controlled_chart(tables["controlled"])]:
            self.assertIn("$schema", chart.to_dict())
        body = result_card("<script>", "A & B", 0.6, color="#257de0")
        self.assertNotIn("<script>", body)
        self.assertIn("A &amp; B", body)
        self.assertIn("does not establish correctness", agreement(["Healthy", "Healthy"]))
