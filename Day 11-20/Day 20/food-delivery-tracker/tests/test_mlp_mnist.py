import unittest

import torch
from models.mlp_mnist import MNISTMLP, train_mnist


class MLPTests(unittest.TestCase):
    def test_model_output_has_ten_digit_classes(self):
        model = MNISTMLP()
        output = model(torch.zeros(4, 1, 28, 28))
        self.assertEqual(tuple(output.shape), (4, 10))

    def test_invalid_record_count_rejected_before_download(self):
        with self.assertRaises(ValueError):
            train_mnist("unused", records=0)

    def test_invalid_training_settings_rejected(self):
        with self.assertRaises(ValueError):
            train_mnist("unused", records=100, epochs=0)


if __name__ == "__main__":
    unittest.main()
