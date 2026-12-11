"""Persist model predictions separately from annotation files."""
from dataclasses import replace
import json
import logging
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock

from .annotation_formats import atomic_json, labelme_document, read_labelme, shapes_to_yolo_lines


PREDICTION_DIR = ".predictions"
PREDICTION_KEY = "imageBrowserPrediction"
LABEL_JSON_LOCK = Lock()


def _isolated_prediction_path(image_path):
    image = Path(image_path)
    return image.parent / PREDICTION_DIR / image.suffix.lstrip(".") / f"{image.stem}.json"


def is_model_prediction(path):
    if path.suffix.lower() != ".json":
        return False
    try:
        with path.open(encoding="utf-8-sig") as file:
            # Sibling prediction files write the marker first, so label scans can skip them cheaply.
            return file.read(128).lstrip().removeprefix("{").lstrip().startswith(f'"{PREDICTION_KEY}"')
    except (OSError, UnicodeError):
        return False


def prediction_matches_image(target, image):
    if not is_model_prediction(target):
        return False
    try:
        data = json.loads(target.read_text(encoding="utf-8-sig"))
        return (target.parent / data["imagePath"]).resolve() == image.resolve()
    except (OSError, ValueError, TypeError, KeyError):
        return False


def prediction_path(image_path):
    image = Path(image_path)
    sibling = image.with_suffix(".json")
    return sibling if prediction_matches_image(sibling, image) else _isolated_prediction_path(image)


def save_prediction(image_path, size, shapes, config):
    image = Path(image_path)
    with LABEL_JSON_LOCK:
        sibling = image.with_suffix(".json")
        target = sibling
        if sibling.exists() and not prediction_matches_image(sibling, image):
            target = _isolated_prediction_path(image)
        if target != sibling and target.exists():
            if not prediction_matches_image(target, image):
                raise ValueError(f"预测保存位置已有其他标签文件：{target}")
        data = {
            PREDICTION_KEY: {"model": config.name, "classes": list(config.classes)},
            **labelme_document(image_path, size, shapes, target),
        }
        atomic_json(target, data)
    return target


def read_prediction(target):
    shapes, data = read_labelme(target, (0, 0), [])
    meta = data.get(PREDICTION_KEY)
    if not isinstance(meta, dict) or not isinstance(meta.get("classes"), list):
        raise ValueError(f"文件不是本软件保存的模型预测：{target}")
    return shapes, meta["classes"]


def export_prediction_txt(paths, image_root, parent):
    root = Path(image_root).resolve()
    destination = Path(parent) / PREDICTION_DIR
    destination.mkdir(exist_ok=True)
    output = Path(mkdtemp(prefix="prediction_txt_", dir=destination))
    classes = {}
    written = skipped = 0
    failures = []
    for path in paths:
        try:
            source = prediction_path(path)
            if not source.is_file():
                skipped += 1
                continue
            if not prediction_matches_image(source, Path(path)):
                raise ValueError(f"预测文件与图片不匹配或无法读取：{source}")
            relative = Path(path).resolve().relative_to(root)
            target = output / "labels" / relative.with_suffix(".txt")
            if target.exists():
                target = target.with_name(f"{relative.name}.txt")
            index = 1
            while target.exists():
                target = target.with_name(f"{relative.name}_{index}.txt")
                index += 1
            shapes, names = read_prediction(source)
            for name in names:
                if not isinstance(name, str) or not name.strip() or "\n" in name or "\r" in name:
                    raise ValueError(f"预测类别名称无效：{source}")
                classes.setdefault(name, len(classes))
            lines = shapes_to_yolo_lines([replace(shape, class_id=classes[shape.class_name]) for shape in shapes])
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("x", encoding="utf-8") as file:
                file.write("\n".join(lines) + ("\n" if lines else ""))
            written += 1
        except Exception as exc:
            logging.getLogger("image_browser").exception("导出预测 TXT 失败：%s", path)
            failures.append({"image": path, "error": str(exc)})
    (output / "classes.txt").write_text("".join(f"{name}\n" for name in classes), encoding="utf-8")
    if failures:
        atomic_json(output / "failures.json", {"failures": failures})
    return output, written, skipped, len(failures)
