import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

SCRIPT = Path(__file__).resolve().parents[1] / "emotion-flashing-face.py"
spec = importlib.util.spec_from_file_location("flashing_face", SCRIPT)
flashing_face = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flashing_face)


class FrameTests(unittest.TestCase):
    def test_synthetic_grayscale_image(self):
        with tempfile.TemporaryDirectory() as directory:
            image_path = Path(directory) / "synthetic.png"
            Image.new("L", (8, 8), color=75).save(image_path)
            face, black = flashing_face.load_frames(image_path)
        self.assertEqual(face.shape, (720, 1280, 3))
        self.assertEqual(face.dtype, np.uint8)
        self.assertTrue(np.all(face == 75))
        self.assertEqual(black.shape, face.shape)
        self.assertEqual(black.dtype, np.uint8)
        self.assertFalse(np.any(black))

    def test_default_image_resolved_relative_to_script(self):
        with patch.object(flashing_face.Image, "open") as open_image:
            open_image.return_value.__enter__.return_value = Image.new("RGB", (8, 8))
            flashing_face.load_frames()
        open_image.assert_called_once_with(SCRIPT.with_name("singer-iu.jpg"))


if __name__ == "__main__":
    unittest.main()
