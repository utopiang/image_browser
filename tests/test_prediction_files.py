import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from src.annotation_formats import LabelShape
from src.prediction_files import export_prediction_txt, prediction_path, read_prediction, save_prediction
from src.tk_app import LabelStore, find_label_for_image, move_with_labels


class PredictionFilesTests(unittest.TestCase):
    def test_move_keeps_labels_and_predictions_linked_after_rename(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "camera" / "frame.jpg"
            image.parent.mkdir()
            image.touch()
            image.with_suffix(".json").write_text('{"imagePath":"frame.jpg","shapes":[]}', encoding="utf-8")
            save_prediction(image, (40, 30), [], SimpleNamespace(name="demo", classes=("part",)))
            destination = root / "moved"
            destination.mkdir()
            (destination / "frame.jpg").touch()
            self.assertEqual(move_with_labels(str(image), str(destination)), (True, 1, ""))
            moved = destination / "frame_1.jpg"
            self.assertTrue(moved.is_file())
            self.assertIn('"imagePath": "frame_1.jpg"', moved.with_suffix(".json").read_text(encoding="utf-8"))
            self.assertEqual(read_prediction(prediction_path(moved)), ([], ["part"]))

    def test_failed_label_move_rolls_back_image(self):
        import shutil
        with TemporaryDirectory() as temp:
            root = Path(temp)
            image = root / "frame.jpg"
            image.touch()
            label = image.with_suffix(".txt")
            label.touch()
            destination = root / "moved"
            move = shutil.move

            def fail_label(src, dst):
                if Path(src) == label:
                    raise PermissionError("label locked")
                return move(src, dst)

            with patch("src.tk_app.shutil.move", side_effect=fail_label):
                success, count, detail = move_with_labels(str(image), str(destination))
            self.assertFalse(success)
            self.assertEqual(count, 0)
            self.assertIn("label locked", detail)
            self.assertTrue(image.is_file())
            self.assertTrue(label.is_file())
            self.assertFalse((destination / image.name).exists())

    def test_model_json_is_isolated_and_txt_preserves_subdirectories(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "dataset"
            folder = images / "train" / "camera_1"
            folder.mkdir(parents=True)
            jpg, png = folder / "frame.jpg", folder / "frame.png"
            ground_truth = jpg.with_suffix(".txt")
            ground_truth.write_text("0 0.5 0.5 0.2 0.2\n", encoding="utf-8")
            config = SimpleNamespace(name="demo", classes=("part",))
            shape = LabelShape(0, "part", "detect", [(.25, .25), (.75, .25), (.75, .75), (.25, .75)], .9)
            jpg_result = save_prediction(jpg, (40, 30), [shape], config)
            png_result = save_prediction(png, (40, 30), [], config)
            self.assertEqual(jpg_result, folder / "frame.json")
            self.assertEqual(png_result, folder / "frame.png.json")
            self.assertEqual(prediction_path(jpg), jpg_result)
            self.assertEqual(prediction_path(png), png_result)
            saved, classes = read_prediction(jpg_result)
            self.assertEqual(classes, ["part"])
            self.assertEqual(saved[0].points, shape.points)
            self.assertEqual(saved[0].confidence, shape.confidence)
            self.assertEqual(read_prediction(png_result), ([], ["part"]))
            self.assertEqual(ground_truth.read_text(encoding="utf-8"), "0 0.5 0.5 0.2 0.2\n")
            self.assertIsNone(find_label_for_image(jpg, images, suffix=".json"))
            store = LabelStore()
            store.configure("auto", "auto", str(images))
            self.assertEqual(store.effective_format(), "yolo")

            output, written, skipped, failures = export_prediction_txt(
                (jpg, png, folder / "untested.jpg"), images, images
            )
            self.assertEqual((written, skipped, failures), (2, 1, 0))
            labels = output / "labels" / "train" / "camera_1"
            self.assertEqual((labels / "frame.txt").read_text(encoding="utf-8").split(),
                             ["0", "0.50000000", "0.50000000", "0.50000000", "0.50000000", "0.90000000"])
            self.assertEqual((labels / "frame.png.txt").read_text(encoding="utf-8"), "")
            self.assertEqual((output / "classes.txt").read_text(encoding="utf-8"), "part\n")
            store.configure("yolo", "auto", str(images))
            self.assertEqual(store._label_index["frame"], [ground_truth])

    def test_append_and_overwrite_existing_labelme(self):
        with TemporaryDirectory() as temp:
            image = Path(temp) / "file.jpg"
            ground_truth = image.with_suffix(".json")
            manual = {"label":"human", "shape_type":"rectangle", "points":[[1,2],[3,4]]}
            ground_truth.write_text(json.dumps({"shapes": [manual], "flags":{"checked":True}}), encoding="utf-8")
            config = SimpleNamespace(name="demo", classes=("part",))
            shape = LabelShape(0, "part", "detect", [(0,0),(1,0),(1,1),(0,1)], .8)
            for _ in range(2):
                target = save_prediction(image, (40, 30), [shape], config)
            self.assertEqual(target, ground_truth)
            data = json.loads(target.read_text(encoding="utf-8"))
            self.assertEqual(len(data["shapes"]), 2)
            self.assertEqual(data["shapes"][0], manual)
            self.assertEqual(len(read_prediction(target)[0]), 1)
            self.assertEqual(prediction_path(image), target)
            config.overwrite_json = True
            save_prediction(image, (40, 30), [shape], config)
            self.assertEqual(len(json.loads(target.read_text(encoding="utf-8"))["shapes"]), 1)
            self.assertFalse(list(target.parent.glob("*.bak")))
            self.assertFalse((target.parent / ".predictions").exists())
            save_prediction(image, (40, 30), [], config)
            self.assertEqual(json.loads(target.read_text(encoding="utf-8"))["shapes"], [])
            target.write_text('{"other": true}', encoding="utf-8")
            with self.assertRaises(ValueError):
                save_prediction(image, (40, 30), [], config)
            self.assertEqual(target.read_text(encoding="utf-8"), '{"other": true}')
