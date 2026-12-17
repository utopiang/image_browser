"""CPU inference for Ultralytics YOLO detection and instance segmentation ONNX models."""
from ast import literal_eval
from dataclasses import dataclass
import math
import os
from pathlib import Path

from PIL import Image

from .annotation_formats import LabelShape


Roi = tuple[float, float, float, float]
FULL_IMAGE_ROI: Roi = (0., 0., 1., 1.)


def validate_roi(values, *, allow_legacy_yaml: bool = False) -> Roi:
    if (not isinstance(values, (tuple, list)) or len(values) != 4
            or any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values)):
        raise ValueError("ROI 需要四个 0 到 1 之间的坐标，顺序为左上 X、Y、右下 X、Y。")
    x1, y1, x2, y2 = values
    # 旧版 YAML 以底边为 Y=0。仅在加载配置时转换为左上原点。
    if allow_legacy_yaml and y1 > y2:
        y1, y2 = 1 - y1, 1 - y2
    if x1 >= x2 or y1 >= y2:
        raise ValueError("ROI 左上 X 必须小于右下 X，左上 Y 必须小于右下 Y（顶部 Y=0）。")
    return x1, y1, x2, y2


def roi_pixel_bounds(size: tuple[int, int], roi: Roi | None) -> tuple[int, int, int, int]:
    width, height = size
    if roi is None:
        return 0, 0, width, height
    x1, y1, x2, y2 = validate_roi(roi)
    left, top, right, bottom = round(x1 * width), round(y1 * height), round(x2 * width), round(y2 * height)
    if left >= right or top >= bottom:
        raise ValueError(f"ROI 在 {width}×{height} 像素的图片上不足一个像素，请扩大范围。")
    return left, top, right, bottom


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_path: Path
    input_size: tuple[int, int] | None
    classes: tuple[str, ...]
    conf_threshold: float
    iou_threshold: float
    roi: Roi | None = None
    task: str | None = None
    resize_method: str = "opencv"
    overwrite_json: bool = True
    model_color: str | None = None


MODEL_TYPES = {
    "yolov8": None, "yolo26": None,
    "yolov8_detect": "detect", "yolo26_detect": "detect",
    "yolov8_seg": "segment", "yolo26_seg": "segment",
}


def load_model_config(path: Path) -> ModelConfig:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("缺少 PyYAML，请安装 requirements.txt 中的依赖。") from exc
    data = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    if not isinstance(data, dict) or data.get("schema_version", 1) != 1:
        raise ValueError("模型 YAML 需要使用 schema_version: 1。")
    model_type = data.get("type")
    if not isinstance(model_type, str) or model_type not in MODEL_TYPES:
        raise ValueError("type 请选择 yolov8 / yolo26，或对应的 _detect / _seg 类型。")
    model_path = data.get("model_path")
    if not isinstance(model_path, str) or not model_path.strip():
        raise ValueError("请在 YAML 中设置 model_path。")
    model_path = (path.parent / model_path).resolve()
    if model_path.suffix.lower() != ".onnx" or not model_path.is_file():
        raise ValueError(f"找不到本地 ONNX 模型：{model_path}")
    size = data.get("input_size")
    if size is not None and not _valid_size(size):
        raise ValueError("input_size 应为两个正整数，顺序为 [宽度, 高度]。")
    names = data.get("classes")
    if not isinstance(names, list) or not names or any(not isinstance(n, str) or not n.strip() for n in names):
        raise ValueError("classes 应为按模型类别 ID 排列的非空名称列表。")
    names = tuple(n.strip() for n in names)
    if len(set(names)) != len(names):
        raise ValueError("classes 中的类别名称不能重复。")
    thresholds = tuple(data.get(key, default) for key, default in (("conf_threshold", 0.25), ("iou_threshold", 0.45)))
    if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in thresholds):
        raise ValueError("conf_threshold 和 iou_threshold 必须在 0 到 1 之间。")
    roi = validate_roi(data["roi"], allow_legacy_yaml=True) if data.get("roi") is not None else None
    return ModelConfig(str(data.get("display_name") or data.get("name") or model_path.stem),
                       model_path, tuple(size) if size is not None else None, names,
                       *thresholds, roi, MODEL_TYPES[model_type])


def _valid_size(size):
    return isinstance(size, (list, tuple)) and len(size) == 2 and all(type(n) is int and n > 0 for n in size)


def _metadata_value(metadata, key):
    try:
        return literal_eval(metadata.get(key, "None"))
    except (ValueError, SyntaxError):
        return None


def _input_size(input_node, requested, metadata):
    shape = input_node.shape
    if (input_node.type != "tensor(float)" or len(shape) != 4 or shape[1] != 3
            or (isinstance(shape[0], int) and shape[0] != 1)):
        raise ValueError(f"模型需要 FP32 RGB NCHW 输入并支持 batch=1，当前为 {input_node.type} {shape}。")
    dimensions = tuple(shape[2:4][::-1])
    if _valid_size(dimensions):
        if requested is not None and requested != dimensions:
            raise ValueError(f"ONNX 输入 [宽, 高] 为 {dimensions}，YAML input_size 为 {requested}。请删除 input_size 或改为模型尺寸。")
        return dimensions
    exported_size = _metadata_value(metadata, "imgsz")
    size = requested or (tuple(reversed(exported_size)) if _valid_size(exported_size) else None)
    if size is None:
        raise ValueError("ONNX 输入是动态尺寸且没有有效 imgsz，请在 YAML 添加 input_size: [宽度, 高度]。")
    if any(isinstance(fixed, int) and fixed != chosen for fixed, chosen in zip(dimensions, size)):
        raise ValueError(f"ONNX 输入 [宽, 高] 为 {dimensions}，无法使用尺寸 {size}。")
    return size


class DetectionSession:
    def __init__(self, config: ModelConfig):
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise RuntimeError("无法加载 ONNX Runtime，请检查 requirements.txt 中的依赖。") from exc
        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        self.session = ort.InferenceSession(str(config.model_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1:
            raise ValueError(f"YOLO 模型需要一个图像输入，实际有 {len(inputs)} 个。")
        metadata = self.session.get_modelmeta().custom_metadata_map
        self.input_size = _input_size(inputs[0], config.input_size, metadata)
        heads = [node for node in outputs if len(node.shape) == 3]
        prototypes = [node for node in outputs if len(node.shape) == 4]
        if (len(heads) != 1 or len(prototypes) > 1 or len(outputs) != len(heads) + len(prototypes)
                or any(node.type != "tensor(float)" or (type(node.shape[0]) is int and node.shape[0] != 1)
                       for node in outputs)):
            raise ValueError(f"无法识别检测或实例分割输出：{[node.shape for node in outputs]}。")
        self.task = "segment" if prototypes else "detect"
        for declared in (metadata.get("task"), config.task):
            if declared and declared != self.task:
                raise ValueError(f"模型任务声明为 {declared}，输出识别为 {self.task}。请核对 YAML type 和模型导出类型。")
        names = _metadata_value(metadata, "names")
        if isinstance(names, (list, tuple, dict)) and len(names) != len(config.classes):
            raise ValueError(f"ONNX 包含 {len(names)} 个类别，YAML classes 有 {len(config.classes)} 项。")
        self.output_names = [heads[0].name] + [node.name for node in prototypes]
        mask_channels = prototypes[0].shape[1] if prototypes else 0
        args = _metadata_value(metadata, "args")
        self._model_decoded = (metadata.get("end2end", "").lower() == "true"
                               or (isinstance(args, dict) and args.get("nms") is True))
        self.config = config
        self.final_results = self._output_layout(heads[0].shape, mask_channels, allow_dynamic=True)
        self.input_name = inputs[0].name

    def _output_layout(self, shape, mask_channels, allow_dynamic=False):
        if allow_dynamic and any(type(value) is not int for value in (shape[1], shape[2], mask_channels)):
            return None
        if self.task == "segment" and mask_channels <= 0:
            raise ValueError("分割模型没有有效的掩膜原型通道。")
        raw = shape[1] == 4 + len(self.config.classes) + mask_channels
        final = shape[2] == 6 + mask_channels
        if raw and final and not self._model_decoded:
            raise ValueError(f"ONNX 输出 {shape} 同时符合两种布局，无法确定解码方式。")
        if not raw and not final:
            raise ValueError(f"无法识别 YOLO 输出 {shape}，请核对 YAML 中的 {len(self.config.classes)} 个类别和模型导出方式。")
        return final and (not raw or self._model_decoded)

    def predict(self, path: str, roi: Roi | None = None):
        import cv2
        import numpy as np

        target_w, target_h = self.input_size
        confidence, iou = self.config.conf_threshold, self.config.iou_threshold
        with Image.open(path) as source:
            width, height = source.size
            region = roi_pixel_bounds(source.size, roi)
            crop = source.crop(region) if region != (0, 0, width, height) else source
            crop_w, crop_h = crop.size
            scale = min(target_w / crop_w, target_h / crop_h)
            resized_w = max(1, min(target_w, round(crop_w * scale)))
            resized_h = max(1, min(target_h, round(crop_h * scale)))
            rgb = crop.convert("RGB")
            if self.config.resize_method == "pillow":
                resized = rgb.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
            else:
                resized = cv2.resize(np.asarray(rgb), (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
        left, top = (target_w - resized_w) // 2, (target_h - resized_h) // 2
        canvas = np.full((target_h, target_w, 3), 114, dtype=np.uint8)
        canvas[top:top + resized_h, left:left + resized_w] = resized
        tensor = np.ascontiguousarray(canvas.transpose(2, 0, 1)[None], dtype=np.float32) / np.float32(255)
        head, *masks = self.session.run(self.output_names, {self.input_name: tensor})
        prototypes = masks[0][0] if masks else None
        if self.final_results is None:
            mask_channels = prototypes.shape[0] if prototypes is not None else 0
            self.final_results = self._output_layout(head.shape, mask_channels)
        boxes, scores, ids, coefficients = self._decode_candidates(head[0], confidence)
        if self.final_results:
            selected = list(range(len(boxes)))
        else:
            selected = []
            for class_id in np.unique(ids):
                indices = np.flatnonzero(ids == class_id)
                retained = cv2.dnn.NMSBoxes(boxes[indices].tolist(), scores[indices].tolist(), confidence, iou)
                selected.extend(indices[np.asarray(retained, dtype=np.intp).reshape(-1)].tolist())
        selected.sort(key=lambda index: (-scores[index], index))
        if prototypes is not None and not np.isfinite(prototypes).all():
            raise ValueError("分割掩膜原型包含 NaN 或无穷值。")
        crop_x, crop_y = region[:2]

        def to_image(points):
            points = np.asarray(points, dtype=np.float64)
            x = (np.clip((points[:, 0] - left) / resized_w, 0, 1) * crop_w + crop_x) / width
            y = (np.clip((points[:, 1] - top) / resized_h, 0, 1) * crop_h + crop_y) / height
            return list(zip(x.tolist(), y.tolist()))

        shapes = []
        for group_id, index in enumerate(selected[:300], 1):
            x, y, w, h = boxes[index]
            class_id = int(ids[index])
            name, score = self.config.classes[class_id], float(scores[index])
            if prototypes is not None:
                valid_region = (left, top, left + resized_w, top + resized_h)
                polygons = self._mask_polygons(prototypes, coefficients[index], boxes[index], valid_region)
                shapes.extend(LabelShape(class_id, name, "segment", to_image(points), score, {"group_id": group_id})
                              for points in polygons)
                continue
            points = to_image([(x, y), (x + w, y), (x + w, y + h), (x, y + h)])
            if points[2][0] > points[0][0] and points[2][1] > points[0][1]:
                shapes.append(LabelShape(class_id, name, "detect", points, score))
        return (width, height), shapes

    def _decode_candidates(self, head, confidence):
        import numpy as np

        rows = head if self.final_results else head.T
        if not np.isfinite(rows).all():
            raise ValueError("模型输出包含 NaN 或无穷值。")
        boxes = rows[:, :4].copy()
        if self.final_results:
            scores, ids, coefficients = rows[:, 4], rows[:, 5], rows[:, 6:]
            boxes[:, 2:] -= boxes[:, :2]
        else:
            end = 4 + len(self.config.classes)
            class_scores = rows[:, 4:end]
            ids = class_scores.argmax(axis=1)
            scores = class_scores[np.arange(len(rows)), ids]
            coefficients = rows[:, end:]
            boxes[:, :2] -= boxes[:, 2:] / 2
        if np.any((scores < 0) | (scores > 1)):
            raise ValueError("模型输出的类别置信度超出 0 到 1。")
        keep = (scores > confidence) & (boxes[:, 2] > 0) & (boxes[:, 3] > 0)
        ids = ids[keep]
        if np.any((ids < 0) | (ids >= len(self.config.classes)) | (ids != np.floor(ids))):
            raise ValueError("模型输出包含不在 YAML classes 范围内的类别 ID。")
        return boxes[keep], scores[keep], ids.astype(np.intp), coefficients[keep]

    def _mask_polygons(self, prototypes, coefficients, box, valid_region):
        import cv2
        import numpy as np

        x, y, w, h = map(float, box)
        left, top, right, bottom = valid_region
        x1, y1 = max(left, math.floor(x)), max(top, math.floor(y))
        x2, y2 = min(right, math.ceil(x + w)), min(bottom, math.ceil(y + h))
        if x1 >= x2 or y1 >= y2:
            return []
        logits = coefficients @ prototypes.reshape(prototypes.shape[0], -1)
        mask = cv2.resize(logits.reshape(prototypes.shape[1:]), self.input_size, interpolation=cv2.INTER_LINEAR)
        binary = (mask[y1:y2, x1:x2] > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE, offset=(x1, y1))
        return [contour.reshape(-1, 2) for contour in contours if len(contour) >= 3 and cv2.contourArea(contour) > 0]
