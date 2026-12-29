import unittest
from app import app


class TestMLPipelineAPI(unittest.TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_health(self):
        r = self.client.get("/health")
        self.assertEqual(r.status_code, 200)
        self.assertTrue(r.get_json()["model_loaded"])

    def test_predict_and_explain(self):
        r = self.client.post("/predict", json={"message": "URGENT! You won a free cash prize! Click now to claim."})
        self.assertEqual(r.status_code, 200)
        data = r.get_json()
        self.assertIn(data["prediction"], ("SPAM", "HAM"))
        self.assertIn("top_tokens", data)

    def test_batch_predict(self):
        r = self.client.post("/predict/batch", json={"messages": ["Hello friend", "WIN FREE MONEY NOW"]})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(len(r.get_json()["results"]), 2)

    def test_security_headers_and_payload_limit(self):
        r = self.client.get("/health")
        self.assertEqual(r.headers.get("X-Content-Type-Options"), "nosniff")
        self.assertEqual(r.headers.get("X-Frame-Options"), "DENY")
        oversized = self.client.post("/predict", json={"message": "X" * 5001})
        self.assertEqual(oversized.status_code, 400)


if __name__ == "__main__":
    unittest.main()
