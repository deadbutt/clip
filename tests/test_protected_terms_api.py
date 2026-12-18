import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from moss_transcribe_diarize.app.server import create_app


class ProtectedTermsApiTest(unittest.TestCase):
    def test_remote_startup_configuration_works_without_a_saved_profile(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(model_path="fake-model", runs_dir=Path(folder) / "runs",
                             translator_base_url="https://example.test/v1", translator_model="configured-model")
            with TestClient(app) as client, patch.object(app.state.manager, "translate", return_value={}) as translate:
                result = client.post("/api/jobs/sample/translate", json={"protected_terms": ["sample"]})
                self.assertEqual(result.status_code, 200)
                translator = translate.call_args.args[1]
                self.assertEqual(translator.model, "configured-model")
                self.assertEqual(translator.protected_terms, ("sample",))
                self.assertEqual(result.json()["translation_engine"], "ai")

    def test_persistence_clearing_and_local_engine_removal(self):
        with tempfile.TemporaryDirectory() as folder:
            runs = Path(folder) / "runs"
            app = create_app(model_path="fake-model", runs_dir=runs)
            with TestClient(app) as client:
                response = client.put("/api/protected-terms", json={"terms": ["Neuro", "GeoGuessr", "Neuro"]})
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json()["terms"], ["Neuro", "GeoGuessr"])
                self.assertEqual(client.put("/api/protected-terms", json={"terms": "wrong"}).status_code, 400)
                job, _ = app.state.manager.create_job_for_upload("test.mp4")
                job.status = "waiting_review"
                job.segments_path.write_text(json.dumps([
                    {"id": "seg_1", "start": 0, "end": 2, "speaker": "S01", "text": "Neuro plays GeoGuessr."},
                ]), encoding="utf-8")
                response = client.post(f"/api/jobs/{job.id}/translate", json={"engine": "hy-mt"})
                self.assertEqual(response.status_code, 400)
                self.assertIn("engine must be 'ai'", response.json()["detail"])
                self.assertEqual(client.put("/api/protected-terms", json={"terms": []}).status_code, 200)
            with TestClient(create_app(model_path="fake-model", runs_dir=runs)) as client:
                self.assertEqual(client.get("/api/protected-terms").json(), {"terms": []})


if __name__ == "__main__":
    unittest.main()
