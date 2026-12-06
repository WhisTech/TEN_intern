import unittest
from unittest.mock import patch

from models.transformer_generation import build_delivery_prompts, generate_updates


class FakeTokenizer:
    eos_token_id = 0


class FakePipeline:
    tokenizer = FakeTokenizer()
    def __call__(self, batch, **kwargs):
        return [[{"generated_text": text + " Your order is on its way."}]
                for text in batch]


class TransformerTests(unittest.TestCase):
    def test_prompt_count_and_content(self):
        prompts = build_delivery_prompts(5)
        self.assertEqual(len(prompts), 5)
        self.assertIn("Food delivery status:", prompts[0])

    def test_zero_records_rejected(self):
        with self.assertRaises(ValueError):
            build_delivery_prompts(0)

    @patch("models.transformer_generation.pipeline", return_value=FakePipeline())
    def test_generation_processes_all_records(self, mock_pipeline):
        result = generate_updates(records=5, batch_size=2)
        self.assertEqual(result["generated_records"], 5)
        self.assertGreaterEqual(result["generation_seconds"], 0)


if __name__ == "__main__":
    unittest.main()
