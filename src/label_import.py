"""File discovery and validation for label imports."""
from pathlib import Path

from .prediction_files import PREDICTION_DIR


AUXILIARY_LABEL_STEMS = {"classes", "classes_names", "labels", "train", "valid", "val", "test"}
IMAGE_PATH_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def read_class_names(path):
    return [line.strip() for line in Path(path).read_text(encoding="utf-8-sig").splitlines()
            if line.strip()]


def _looks_like_image_path(line):
    return "/" in line or "\\" in line or any(ext in line.lower() for ext in IMAGE_PATH_EXTENSIONS)


def _count_yolo_labels(file, class_count, cancelled):
    try:
        lines = [line for line in file.read_text(encoding="utf-8-sig").splitlines() if line.strip()]
    except OSError:
        return 0
    if 2 * sum(map(_looks_like_image_path, lines)) >= len(lines):
        return 0
    for line in lines:
        if cancelled.is_set():
            return 0
        parts = line.split()
        try:
            cid = int(parts[0])
            for value in parts[1:]:
                float(value)
        except ValueError as exc:
            raise ValueError(f"{file.name} 包含无效标签行（类别 ID 或坐标格式错误）") from exc
        if len(parts) < 5:
            raise ValueError(f"{file.name} 坐标数量不足")
        if not class_count:
            raise ValueError("YOLO 标签缺少类别表，请在此窗口选择或导入类别文件")
        if not 0 <= cid < class_count:
            raise ValueError(f"{file.name} 的类别 ID {cid} 超出类别表范围（{class_count} 类）")
    return len(lines)


def check_yolo_directory(path, class_file, class_count, cancelled, report):
    files = []
    for file in path.rglob("*.txt"):
        if cancelled.is_set():
            return 0
        if (file.stem.lower() not in AUXILIARY_LABEL_STEMS
                and PREDICTION_DIR not in file.relative_to(path).parts
                and file != class_file and file.is_file()):
            files.append(file)
            report(len(files), None)

    total = len(files)
    report(0, total)
    count = 0
    for checked, file in enumerate(files, 1):
        if cancelled.is_set():
            return 0
        count += _count_yolo_labels(file, class_count, cancelled)
        report(checked, total)
    return count
