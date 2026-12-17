"""Store model predictions in image-side LabelMe JSON files."""
from dataclasses import replace
import json
import logging
from pathlib import Path
from tempfile import mkdtemp
from threading import Lock

from .annotation_formats import atomic_json, labelme_document, read_labelme, shapes_to_yolo_lines


PREDICTION_DIR = ".predictions"
PREDICTION_KEY = "imageBrowserPrediction"
MERGED_KEY = "imageBrowserMerged"
LABEL_JSON_LOCK = Lock()


def file_stamp(path):
    """只读取文件属性，用于判断缓存对应的文件是否仍然存在或已被替换。"""
    try:
        info = path.stat()
    except (FileNotFoundError, NotADirectoryError):
        return None
    return info.st_mtime_ns, info.st_size, info.st_ino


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
    try:
        data = json.loads(target.read_text(encoding="utf-8-sig"))
        return (isinstance(data, dict) and (PREDICTION_KEY in data or MERGED_KEY in data)
                and (target.parent / data["imagePath"]).resolve() == image.resolve())
    except (OSError, ValueError, TypeError, KeyError):
        return False


def prediction_path(image_path):
    image = Path(image_path)
    sibling = image.with_suffix(".json")
    for candidate in (sibling, image.with_name(image.name + ".json")):
        if prediction_matches_image(candidate, image):
            return candidate
    legacy = _isolated_prediction_path(image)
    return legacy if legacy.is_file() else sibling


def _shape_key(shape):
    points = shape["points"]
    kind = shape.get("shape_type")
    if kind == "rectangle":
        xs, ys = zip(*points)
        points = [(min(xs), min(ys)), (max(xs), max(ys))]
    return shape["label"], kind, tuple((round(x, 5), round(y, 5)) for x, y in points)


def merge_manual_edits(document, target, image, size):
    """将未采纳的预测保留在同一个 LabelMe 文档中。调用方持有 LABEL_JSON_LOCK。"""
    if not target.is_file():
        return
    current = json.loads(target.read_text(encoding="utf-8-sig"))
    if not isinstance(current, dict) or not isinstance(current.get("shapes"), list):
        raise ValueError(f"已有 JSON 并非 LabelMe 标注：{target}")
    if not (PREDICTION_KEY in current or MERGED_KEY in current):
        return
    if not prediction_matches_image(target, image):
        raise ValueError(f"预测文件对应其他图片：{target}")
    seen = {_shape_key(item) for item in document["shapes"]}
    for item in current["shapes"]:
        if MERGED_KEY in current and not item.get("imageBrowserPredicted"):
            continue
        if current.get("coordinateSystem") == "normalized":
            item["points"] = [[x * size[0], y * size[1]] for x, y in item["points"]]
        if _shape_key(item) in seen:
            continue
        item["imageBrowserPredicted"] = True
        document["shapes"].append(item)
        document[MERGED_KEY] = current.get(MERGED_KEY, current.get(PREDICTION_KEY))


def save_prediction(image_path, size, shapes, config):
    image = Path(image_path)
    with LABEL_JSON_LOCK:
        target = image.with_suffix(".json")
        alternate = image.with_name(image.name + ".json")
        if prediction_matches_image(alternate, image):
            target = alternate
        old = None
        if target.exists():
            old = json.loads(target.read_text(encoding="utf-8-sig"))
            if not isinstance(old, dict) or not isinstance(old.get("shapes"), list):
                raise ValueError(f"已有 JSON 并非 LabelMe 标注：{target}")
            reference = old.get("imagePath")
            if reference and (target.parent / reference).resolve() != image.resolve():
                if target == alternate or alternate.exists() or Path(reference).stem != image.stem:
                    raise ValueError(f"已有 JSON 对应其他图片：{target}")
                target, old = alternate, None
        overwrite = getattr(config, "overwrite_json", False)
        merged = old is not None and PREDICTION_KEY not in old
        key = MERGED_KEY if merged else PREDICTION_KEY
        doc = labelme_document(image_path, size, shapes, target)
        incoming = doc.pop("shapes")
        prior = []
        classes = list(config.classes)
        if old is not None:
            doc.update(old)
            meta = doc.pop(key, {})
            doc["imagePath"] = image.name
            doc["imageWidth"], doc["imageHeight"] = size
            if not overwrite:
                prior = old["shapes"]
                classes = list(dict.fromkeys([*classes, *meta.get("classes", [])]))
                if old.get("coordinateSystem") == "normalized":
                    for item in incoming:
                        item["points"] = [(x / size[0], y / size[1]) for x, y in item["points"]]
            else:
                doc.pop("coordinateSystem", None)
        seen = {_shape_key(item) for item in prior}
        for item in incoming:
            identity = _shape_key(item)
            if identity in seen:
                continue
            seen.add(identity)
            if merged:
                item["imageBrowserPredicted"] = True
            prior.append(item)
        doc["shapes"] = prior
        data = {key: {"model": config.name, "classes": classes}, **doc}
        atomic_json(target, data)
    return target


def read_prediction(target):
    shapes, data = read_labelme(target, (0, 0), [], predictions=True)
    meta = data.get(PREDICTION_KEY, data.get(MERGED_KEY))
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
                if source == Path(path).with_suffix(".json") and not is_model_prediction(source):
                    skipped += 1
                    continue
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
