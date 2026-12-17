from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PIL import Image

from src.model_inference import DetectionSession, FULL_IMAGE_ROI, ModelConfig, load_model_config, roi_pixel_bounds, validate_roi


class ModelInferenceTests(unittest.TestCase):
    def test_x_anylabeling_yaml_and_yolo26_final_boxes_infer_size_and_task(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "side.onnx").touch()
            yaml_path = root / "model.yaml"
            yaml_path.write_text(
                "type: yolov8\nname: side\nprovider: Ultralytics\ndisplay_name: Side\n"
                "model_path: side.onnx\niou_threshold: 0.4\nconf_threshold: 0.25\nclasses: [part]\n",
                encoding="utf-8",
            )
            config = load_model_config(yaml_path)
            self.assertIsNone(config.input_size)
            self.assertEqual(config.name, "Side")
            runtime = self._runtime([1, 3, 96, 128], {"task": "detect", "end2end": "True"}, [1, 3, 6])
            runtime.run.return_value = [np.array([[[32, 24, 96, 72, .9, 0],
                                                  [32, 24, 96, 72, .8, 0],
                                                  [0, 0, 0, 0, 0, 0]]], dtype=np.float32)]
            with patch("onnxruntime.InferenceSession", return_value=runtime):
                detector = DetectionSession(config)
            self.assertEqual(detector.input_size, (128, 96))
            self.assertEqual(detector.task, "detect")
            path = root / "image.png"
            Image.new("RGB", (128, 96)).save(path)
            _, predictions = detector.predict(str(path))
            self.assertEqual(len(predictions), 2)
            np.testing.assert_allclose(predictions[0].points[::2], [(.25, .25), (.75, .75)])

    def test_mask_output_identifies_segmentation_and_restores_roi(self):
        config = ModelConfig("demo", Path("demo.onnx"), None, ("part",), .25, .45)
        raw = np.array([[[32, 0], [32, 0], [32, 0], [16, 0], [.9, 0], [1, 0]]], dtype=np.float32)
        final = np.array([[[16, 24, 48, 40, .9, 0, 1], [0, 0, 0, 0, 0, 0, 0]]], dtype=np.float32)
        for name, head in (("raw", raw), ("final", final)):
            with self.subTest(layout=name), TemporaryDirectory() as temp:
                proto = np.ones((1, 1, 16, 16), dtype=np.float32)
                runtime = self._runtime(["batch", 3, "height", "width"], {"imgsz": "[64, 64]"},
                                        [1, "output_dim1", "output_dim2"], [1, "masks", 16, 16])
                runtime.run.return_value = [head, proto]
                with patch("onnxruntime.InferenceSession", return_value=runtime):
                    detector = DetectionSession(config)
                self.assertEqual(detector.task, "segment")
                path = Path(temp) / "image.png"
                Image.new("RGB", (160, 80)).save(path)
                _, (shape,) = detector.predict(str(path), (.25, .25, .75, .75))
                self.assertEqual(shape.kind, "segment")
                self.assertEqual(shape.class_name, "part")
                np.testing.assert_allclose(np.min(shape.points, axis=0), (.375, .375))

    @staticmethod
    def _runtime(input_shape, metadata, *output_shapes):
        runtime = Mock()
        runtime.get_inputs.return_value = [SimpleNamespace(name="images", type="tensor(float)", shape=input_shape)]
        runtime.get_outputs.return_value = [
            SimpleNamespace(name=f"output{index}", type="tensor(float)", shape=shape)
            for index, shape in enumerate(output_shapes)
        ]
        runtime.get_modelmeta.return_value = SimpleNamespace(custom_metadata_map=metadata)
        return runtime

    def test_yaml_roi_preserves_lower_half(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "side.onnx").touch()
            path = root / "model.yaml"
            for roi in ("[0, 0.5, 1, 0]", "[0, 0.5, 1, 1]"):
                path.write_text("type: yolov8\nmodel_path: side.onnx\nclasses: [part]\nroi: " + roi, encoding="utf-8")
                self.assertEqual(load_model_config(path).roi, (0, .5, 1, 1))

    def test_roi_bounds_reject_invalid_and_subpixel_regions(self):
        self.assertEqual(roi_pixel_bounds((320, 180), FULL_IMAGE_ROI), (0, 0, 320, 180))
        self.assertEqual(roi_pixel_bounds((320, 180), (.25, .25, .75, .75)), (80, 45, 240, 135))
        self.assertEqual(roi_pixel_bounds((320, 180), (0, .5, 1, 1)), (0, 90, 320, 180))
        for invalid in ((0, 1, 1, 0), (0, 0, 0, 1), (0, float("nan"), 1, 1), (-.1, 0, 1, 1), (0, .5, 1, .5)):
            with self.subTest(roi=invalid), self.assertRaises(ValueError):
                validate_roi(invalid)
        with self.assertRaisesRegex(ValueError, "320×180"):
            roi_pixel_bounds((320, 180), (.00001, 0, .00002, 1))

    def test_roi_letterbox_restores_full_image_coordinates_and_uses_config_thresholds(self):
        detector = DetectionSession.__new__(DetectionSession)
        detector.config = ModelConfig("demo", Path("demo.onnx"), (64, 64), ("part",), .75, .45)
        detector.input_size = (64, 64)
        detector.final_results = False
        detector.output_names = ["output0"]
        detector.input_name = "images"
        detector.session = Mock()
        # Identical candidates demonstrate NMS; the distant third candidate is below the YAML threshold.
        output = np.array([[[32, 32, 58], [32, 32, 32], [32, 32, 4], [16, 16, 4], [.9, .85, .7]]], dtype=np.float32)
        detector.session.run.return_value = [output]
        with TemporaryDirectory() as temp:
            path = Path(temp) / "image.png"
            image = Image.new("RGB", (160, 80), (255, 0, 0))
            image.paste((0, 255, 0), (40, 20, 120, 60))
            image.save(path)

            size, predictions = detector.predict(str(path), (.25, .25, .75, .75))
            self.assertEqual(size, (160, 80))
            prediction, = predictions
            np.testing.assert_allclose(prediction.points, [(.375, .375), (.625, .375), (.625, .625), (.375, .625)])
            tensor = detector.session.run.call_args.args[1]["images"]
            self.assertEqual(tensor.shape, (1, 3, 64, 64))
            np.testing.assert_allclose(tensor[0, :, 32, 32], [0, 1, 0])
            np.testing.assert_allclose(tensor[0, :, 0, 0], [114 / 255] * 3)
            self.assertEqual(detector.predict(str(path)), detector.predict(str(path), FULL_IMAGE_ROI))

            # 3840→1280 等比例缩小时，OpenCV 线性插值采样每个 3×3 块的中心。
            pixels = np.zeros((108, 192, 3), dtype=np.uint8)
            pixels[1::3, 1::3, 0] = 255
            Image.fromarray(pixels).save(path)
            detector.predict(str(path))
            tensor = detector.session.run.call_args.args[1]["images"]
            np.testing.assert_array_equal(tensor[0, 0, 14:50], 1)
            np.testing.assert_array_equal(tensor[0, 1:, 14:50], 0)
