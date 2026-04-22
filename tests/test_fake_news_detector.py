import unittest

from src.fake_news_detector.classifier import (
    build_sample_prediction,
    load_dataset,
    predict,
    tokenize,
    train_model,
)


class FakeNewsDetectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = train_model(load_dataset())

    def test_tokenize_removes_common_stop_words(self):
        tokens = tokenize("The city announced an official report on rainfall.")
        self.assertNotIn("the", tokens)
        self.assertIn("city", tokens)

    def test_predict_fake_text(self):
        text = "Secret cure hidden by powerful groups works instantly for everyone."
        result = predict(text, self.model)
        self.assertEqual(result["label"], "fake")

    def test_predict_real_text(self):
        text = "The education board published official exam results after the review meeting."
        result = predict(text, self.model)
        self.assertEqual(result["label"], "real")

    def test_build_sample_prediction_shape(self):
        result = build_sample_prediction()
        self.assertIn(result["label"], {"real", "fake"})
        self.assertGreaterEqual(result["confidence"], 50.0)


if __name__ == "__main__":
    unittest.main()
