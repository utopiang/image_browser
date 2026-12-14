"""Connect model inference to the existing prediction layer."""
from collections import OrderedDict
import logging
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

from .model_inference import DetectionSession, FULL_IMAGE_ROI, load_model_config, validate_roi
from .prediction_files import export_prediction_txt, prediction_matches_image, prediction_path, read_prediction, save_prediction


class InferenceMixin:
    def _build_inference_controls(self, parent):
        self._prefer_model_predictions = True
        self._inference_status = tk.StringVar(value="请选择模型 YAML")
        self._inference_config = None
        self._inference_session = None
        self._inference_cancel = None
        self._inference_failed = []
        self._inference_request_paths = ()
        self._inference_request_roi = None
        self._model_results = OrderedDict()
        self._prediction_exporting = False
        self._inference_model_details = tk.StringVar()
        self._inference_use_roi = tk.BooleanVar(value=False)
        self._inference_roi_top_left = tk.StringVar(value="0, 0")
        self._inference_roi_bottom_right = tk.StringVar(value="1, 1")
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(0, 6))
        panel = ttk.Frame(parent)

        def toggle():
            if panel.winfo_manager():
                panel.pack_forget()
                toggle_button.configure(text="展开模型推理")
            else:
                panel.pack(fill="x", after=row, pady=(0, 6))
                toggle_button.configure(text="收起模型推理")

        toggle_button = ttk.Button(row, text="展开模型推理", command=toggle)
        toggle_button.pack(side="left")
        self._inference_load_button = ttk.Button(panel, text="加载 YAML…", command=self._choose_inference_config)
        self._inference_load_button.pack(anchor="w")
        ttk.Label(panel, textvariable=self._inference_model_details, wraplength=270, style="Hint.TLabel").pack(fill="x", pady=(4, 0))
        ttk.Label(panel, textvariable=self._inference_status, wraplength=270, style="Hint.TLabel").pack(fill="x", pady=4)
        self._inference_roi_toggle = ttk.Checkbutton(panel, text="仅推理 ROI 区域",
                                                     variable=self._inference_use_roi, command=self._refresh_inference_roi)
        self._inference_roi_toggle.pack(anchor="w")
        self._inference_roi_fields = ttk.Frame(panel)
        for column, (label, variable) in enumerate((
            ("左上 X, Y", self._inference_roi_top_left), ("右下 X, Y", self._inference_roi_bottom_right)
        )):
            ttk.Label(self._inference_roi_fields, text=label).grid(row=0, column=column, sticky="w", padx=(0, 10))
            ttk.Entry(self._inference_roi_fields, width=12, textvariable=variable).grid(row=1, column=column, sticky="w", padx=(0, 10))
        ttk.Label(self._inference_roi_fields, text="坐标 0–1，顶部 Y=0，底部 Y=1",
                  style="Hint.TLabel").grid(row=2, columnspan=2, sticky="w")
        actions = ttk.Frame(panel)
        actions.pack(fill="x", pady=4)
        self._inference_current_button = ttk.Button(actions, text="推理当前图", command=self._infer_current_image)
        self._inference_current_button.pack(side="left")
        self._inference_batch_button = ttk.Button(actions, text="批量推理…", command=self._infer_batch)
        self._inference_batch_button.pack(side="left", padx=4)
        self._inference_cancel_button = ttk.Button(actions, text="取消", command=self._cancel_inference)
        self._inference_cancel_button.pack(side="left")
        self._inference_export_button = ttk.Button(panel, text="导出预测 TXT…", command=self._export_model_predictions)
        self._inference_export_button.pack(anchor="w")
        self._inference_recovery = ttk.Frame(panel)
        self._inference_details_button = ttk.Button(self._inference_recovery, text="查看失败项", command=lambda: self._show_task_failures("推理失败明细", self._inference_failed))
        self._inference_details_button.pack(side="left")
        self._inference_retry_button = ttk.Button(self._inference_recovery, text="重试失败项", command=self._retry_inference)
        self._inference_retry_button.pack(side="left", padx=4)
        self._refresh_inference_buttons()

    def _refresh_inference_buttons(self):
        cancel = self._inference_cancel
        busy = cancel is not None or self._prediction_exporting
        for button in (self._inference_load_button, self._inference_export_button, self._inference_roi_toggle):
            button.state(["disabled" if busy else "!disabled"])
        for button in (self._inference_current_button, self._inference_batch_button):
            button.state(["disabled" if busy or self._inference_config is None else "!disabled"])
        self._inference_cancel_button.state(["!disabled" if cancel is not None and not cancel.is_set() else "disabled"])
        self._inference_details_button.state(["!disabled" if self._inference_failed else "disabled"])
        self._inference_retry_button.state(["!disabled" if self._inference_failed and not busy else "disabled"])
        if self._inference_failed:
            self._inference_recovery.pack(fill="x", pady=(4, 0))
        else:
            self._inference_recovery.pack_forget()

    def _refresh_inference_roi(self):
        if self._inference_use_roi.get():
            self._inference_roi_fields.pack(fill="x", after=self._inference_roi_toggle)
        else:
            self._inference_roi_fields.pack_forget()

    def _inference_roi(self):
        if not self._inference_use_roi.get():
            return None
        values = []
        for variable in (self._inference_roi_top_left, self._inference_roi_bottom_right):
            pair = variable.get().replace("，", ",").split(",")
            try:
                if len(pair) != 2:
                    raise ValueError
                values.extend(map(float, pair))
            except ValueError:
                raise ValueError("左上和右下分别输入 X, Y，例如 0, 0 和 1, 1。") from None
        return validate_roi(values)

    def _choose_inference_config(self):
        if self._inference_cancel is not None:
            return
        name = filedialog.askopenfilename(parent=self.root, title="加载推理模型配置",
                                          filetypes=[("YAML", "*.yaml *.yml")])
        if not name:
            return
        try:
            config = load_model_config(Path(name))
        except Exception as exc:
            self._show_inference_error("模型配置加载失败", str(exc))
            return
        self._inference_config = config
        self._inference_failed = []
        self._refresh_inference_buttons()
        self._inference_session = None
        self._model_results.clear()
        x1, y1, x2, y2 = config.roi or FULL_IMAGE_ROI
        self._inference_use_roi.set(config.roi is not None)
        self._inference_roi_top_left.set(f"{x1:g}, {y1:g}")
        self._inference_roi_bottom_right.set(f"{x2:g}, {y2:g}")
        self._refresh_inference_roi()
        self._show_inference_model_details(config)
        self._inference_status.set("模型配置已加载")
        self.render_image()

    def _show_inference_model_details(self, config, session=None):
        if session is None:
            size = "首次推理时读取 ONNX 尺寸"
        else:
            width, height = session.input_size
            task = "实例分割" if session.task == "segment" else "目标检测"
            size = f"{task} · ONNX 输入 {width}×{height}"
        iou = f"NMS IoU {config.iou_threshold:g}"
        if session is not None and session.final_results:
            iou = "模型输出最终结果"
        self._inference_model_details.set(f"{config.name} · {size}\n置信度 {config.conf_threshold:g} · {iou}")

    def _using_model_predictions(self, path):
        return self._prefer_model_predictions and self._model_predictions_for(path) is not None

    def _model_predictions_for(self, path):
        if not path:
            return None
        if path not in self._model_results:
            try:
                source = prediction_path(path)
                if not prediction_matches_image(source, Path(path)):
                    return None
                shapes, _ = read_prediction(source)
            except FileNotFoundError:
                return None
            except Exception:
                logging.getLogger("image_browser").exception("无法读取模型预测：%s", path)
                shapes = None
            self._remember_model_prediction(path, shapes)
        return self._model_results[path]

    def _remember_model_prediction(self, path, shapes):
        self._model_results[path] = shapes
        self._model_results.move_to_end(path)
        if len(self._model_results) > 32:
            self._model_results.popitem(last=False)

    def _has_predictions_for(self, path):
        return self._using_model_predictions(path) or bool(self.pred_label_dir_var.get())

    def _infer_current_image(self):
        if self._current_module not in self.IMAGE_SECTIONS or not 0 <= self.current_index < len(self.image_paths):
            self._show_inference_error("模型推理", "请先打开一张图片。")
            return
        self._start_inference((self.image_paths[self.current_index],))

    def _infer_batch(self):
        if self._inference_cancel is not None:
            return
        if self._inference_config is None:
            self._show_inference_error("模型推理", "请先加载模型 YAML。")
            return
        paths = self._choose_image_scope("批量推理", detail="预测保存到图片旁的同名 JSON，遇到同名冲突时保存到 .predictions。",
                                         action_label="开始推理")
        if paths:
            self._start_inference(paths, batch=True)

    def _retry_inference(self):
        self._start_inference(tuple(path for path, _ in self._inference_failed), batch=True, retry=True)

    def _start_inference(self, paths, batch=False, retry=False):
        if not paths:
            return
        if self._inference_cancel is not None or self._prediction_exporting:
            self._inference_status.set("请等待当前推理或导出任务完成。")
            return
        config = self._inference_config
        if config is None:
            self._show_inference_error("模型推理", "请先加载模型 YAML。")
            return
        if self._has_label_source():
            classes = self.label_store.classes
            invalid = [name for name in config.classes if classes.count(name) != 1]
            if invalid:
                shown = "、".join(invalid[:5])
                self._show_inference_error("模型类别无法匹配",
                                           f"请核对当前人工类别表，以下模型类别缺失或重名：{shown}")
                return
        try:
            roi = self._inference_request_roi if retry else self._inference_roi()
        except ValueError as exc:
            self._show_inference_error("ROI 设置无效", str(exc))
            return
        self._inference_request_paths = paths
        self._inference_request_roi = roi
        self._inference_failed = []
        self._inference_cancel = Event()
        self._refresh_inference_buttons()
        self.show_pred_var.set(True)
        self.labels_visible.set(True)
        scope = "全图" if roi is None or roi == FULL_IMAGE_ROI else "ROI"
        self._inference_status.set(f"正在进行{scope}推理 · {len(paths)} 张图片…")
        try:
            self._run_thread(self._inference_worker, config, self._inference_session, paths, batch,
                             roi, self._inference_cancel)
        except RuntimeError as exc:
            self._inference_cancel = None
            self._refresh_inference_buttons()
            self._show_inference_error("无法启动推理", str(exc))
            return
        self.set_busy(f"[推理] 正在{scope}推理 · {len(paths)} 张图片…", None)
        self.render_image()

    def _cancel_inference(self):
        if self._inference_cancel is not None:
            self._inference_cancel.set()
            self._refresh_inference_buttons()
            self._inference_status.set("正在取消，当前图片处理完成后停止…")

    def _inference_worker(self, config, session, paths, batch, roi, cancel):
        log = logging.getLogger("image_browser")
        try:
            session = session or DetectionSession(config)
            if not batch:
                payload = None
                if not cancel.is_set():
                    size, shapes = session.predict(paths[0], roi)
                    save_prediction(paths[0], size, shapes, config)
                    payload = (paths[0], shapes)
            else:
                payload = self._run_batch_predictions(session, paths, roi, cancel)
        except Exception as exc:
            log.exception("模型推理失败，模型 %s，首张图片 %s", config.model_path, paths[0])
            self.task_queue.put(("inference_done", (cancel, session, batch, None, str(exc))))
        else:
            self.task_queue.put(("inference_done", (cancel, session, batch, payload, None)))

    def _run_batch_predictions(self, session, paths, roi, cancel):
        succeeded = 0
        failures = []
        for index, path in enumerate(paths, 1):
            if cancel.is_set():
                break
            try:
                size, shapes = session.predict(path, roi)
                save_prediction(path, size, shapes, session.config)
                succeeded += 1
            except Exception as exc:
                logging.getLogger("image_browser").exception("批量推理失败：%s", path)
                failures.append((path, str(exc)))
            if index == len(paths) or index % 5 == 0:
                self.task_queue.put(("inference_progress", (cancel, index, len(paths), len(failures))))
        return succeeded, failures

    def _apply_inference_progress(self, payload):
        cancel, done, total, failed = payload
        if cancel is self._inference_cancel and not cancel.is_set():
            msg = f"正在推理 {done}/{total} · 失败 {failed} 张"
            self._inference_status.set(msg)
            # 同步到底部统一进度条（与导入 / 类别筛选一致，完成 100 后自动归零）
            self.set_busy(f"[推理] {msg}", min(95.0, done / max(total, 1) * 95.0))

    def _apply_inference_result(self, payload):
        cancel, session, batch, result, error = payload
        if cancel is not self._inference_cancel:
            return
        self._inference_cancel = None
        self._inference_session = session
        if session is not None:
            self._show_inference_model_details(session.config, session)
        if error is not None:
            self._inference_failed = [(path, error) for path in self._inference_request_paths]
            self._refresh_inference_buttons()
            self.set_busy("[推理] 推理失败", 100)
            self._show_inference_error("推理失败", error)
            return
        if batch:
            succeeded, failures = result
            self._inference_failed = failures
            if succeeded:
                self._model_results.clear()
                self._prefer_model_predictions = True
            status = "批量推理已取消" if cancel.is_set() else "批量推理完成"
            remaining = max(0, len(self._inference_request_paths) - succeeded - len(failures))
            status = f"{status} · 成功 {succeeded} 张，失败 {len(failures)} 张，未处理 {remaining} 张"
        elif result is None:
            status = "推理已取消"
        else:
            path, shapes = result
            self._remember_model_prediction(path, shapes)
            self._prefer_model_predictions = True
            status = f"{Path(path).name} · 检出 {len(shapes)} 个目标" if shapes else f"{Path(path).name} · 未检出目标"
            status += f"\n已保存：{prediction_path(path)}"
        self._inference_status.set(status)
        self._refresh_inference_buttons()
        self.log_label(status)
        # 底部进度条置完成态（100 后自动归零），首行作为摘要
        self.set_busy(f"[推理] {status.splitlines()[0]}", 100)
        if self._current_module in self.IMAGE_SECTIONS:
            self.render_image()

    def _export_model_predictions(self):
        if self._prediction_exporting or self._inference_cancel is not None:
            self._inference_status.set("请等待当前推理或导出任务完成。")
            return
        image_root = self.dir_var.get()
        if not image_root or not self.image_paths:
            self._show_inference_error("导出预测 TXT", "请先打开图片文件夹。")
            return
        paths = self._choose_image_scope("导出预测 TXT", detail="导出所选范围中已保存的模型预测。", action_label="选择输出目录…")
        if not paths:
            return
        parent = filedialog.askdirectory(parent=self.root, title=f"导出当前列表（{len(paths)} 张图片）的预测 TXT")
        if not parent:
            return
        self._prediction_exporting = True
        self._refresh_inference_buttons()
        self._inference_status.set("正在导出已保存的模型预测 TXT…")
        try:
            self._run_thread(self._prediction_txt_worker, paths, image_root, parent)
        except RuntimeError as exc:
            self._prediction_exporting = False
            self._refresh_inference_buttons()
            self._show_inference_error("导出预测 TXT 失败", str(exc))

    def _prediction_txt_worker(self, paths, image_root, parent):
        try:
            result = export_prediction_txt(paths, image_root, parent)
        except Exception as exc:
            logging.getLogger("image_browser").exception("导出预测 TXT 失败：%s", parent)
            self.task_queue.put(("prediction_txt_done", (None, str(exc))))
        else:
            self.task_queue.put(("prediction_txt_done", (result, None)))

    def _apply_prediction_txt_result(self, payload):
        result, error = payload
        self._prediction_exporting = False
        self._refresh_inference_buttons()
        if error:
            self._show_inference_error("导出预测 TXT 失败", error)
            return
        output, written, skipped, failed = result
        status = f"已导出 {written} 张，未推理 {skipped} 张，失败 {failed} 张\n{output}"
        if failed:
            status += "\n失败明细见 failures.json。"
        self._inference_status.set(status)
        self.log_label(status)

    def _show_inference_error(self, title, detail):
        logging.getLogger("image_browser").warning("%s：%s", title, detail)
        self._inference_status.set(f"{title} · {detail}")
        messagebox.showerror(title, detail, parent=self.root)
