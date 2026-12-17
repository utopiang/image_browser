"""Connect model inference to the existing prediction layer."""
from collections import OrderedDict
from dataclasses import replace
import logging
from pathlib import Path
from threading import Event
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from PIL import Image

from .model_inference import DetectionSession, FULL_IMAGE_ROI, load_model_config, validate_roi
from .prediction_files import export_prediction_txt, file_stamp, prediction_matches_image, prediction_path, read_prediction, save_prediction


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
        self._resize_choice = ttk.Combobox(panel, state="readonly", width=24,
                                           values=("缩放 · OpenCV 双线性（默认）", "缩放 · Pillow 双线性（抗锯齿）"))
        self._resize_choice.current(0)
        self._resize_choice.pack(fill="x", pady=(5, 2))
        thresholds = ttk.Frame(panel)
        thresholds.pack(fill="x")
        self._conf_value = tk.StringVar(value="0.25")
        self._iou_value = tk.StringVar(value="0.45")
        self._threshold_fields = []
        for title, variable in (("置信度", self._conf_value), ("IoU", self._iou_value)):
            ttk.Label(thresholds, text=title).pack(side="left")
            field = ttk.Spinbox(thresholds, textvariable=variable, from_=0, to=1, increment=0.01, width=6)
            field.pack(side="left", padx=(3, 6))
            self._threshold_fields.append(field)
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
        self._overwrite_json = tk.BooleanVar(value=bool(self.config.get("inference_overwrite_json", True)))
        self._overwrite_toggle = ttk.Checkbutton(panel, text="标签覆盖（未勾选时追加到同名 JSON）",
                                                 variable=self._overwrite_json, command=self._save_config)
        self._overwrite_toggle.pack(fill="x", before=actions)
        self._inference_recovery = ttk.Frame(panel)
        self._inference_details_button = ttk.Button(self._inference_recovery, text="查看失败项", command=lambda: self._show_task_failures("推理失败明细", self._inference_failed))
        self._inference_details_button.pack(side="left")
        self._inference_retry_button = ttk.Button(self._inference_recovery, text="重试失败项", command=self._retry_inference)
        self._inference_retry_button.pack(side="left", padx=4)
        self._refresh_inference_buttons()

    def _refresh_inference_buttons(self):
        cancel = self._inference_cancel
        busy = cancel is not None or self._prediction_exporting
        for button in (self._inference_load_button, self._inference_roi_toggle,
                       self._overwrite_toggle, self._resize_choice, *self._threshold_fields):
            button.state(["disabled" if busy else "!disabled"])
        for button in (self._inference_current_button, self._inference_batch_button):
            button.state(["disabled" if busy or self._inference_config is None else "!disabled"])
        self._inference_cancel_button.state(["!disabled" if cancel is not None and not cancel.is_set() else "disabled"])
        if cancel is not None:
            if not self._inference_cancel_button.winfo_manager():
                self._inference_cancel_button.pack(side="left", padx=(4, 0))
        elif self._inference_cancel_button.winfo_manager():
            self._inference_cancel_button.pack_forget()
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
        self._conf_value.set(str(config.conf_threshold))
        self._iou_value.set(str(config.iou_threshold))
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
        iou = ""
        if session is not None and session.final_results:
            iou = "\n模型已输出最终框，IoU 不参与筛选"
        self._inference_model_details.set(f"{config.name} · {size}{iou}")

    def _using_model_predictions(self, path):
        return self._prefer_model_predictions and self._model_predictions_for(path) is not None

    def _prediction_file_changed(self, path):
        cached = self._model_results.get(path)
        return bool(cached and file_stamp(cached[1]) != cached[2])

    def _model_predictions_for(self, path):
        if not path:
            return None
        if self._prediction_file_changed(path):
            self._model_results.pop(path)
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
        return self._model_results[path][0]

    def _remember_model_prediction(self, path, shapes):
        source = prediction_path(path)
        self._model_results[path] = (shapes, source, file_stamp(source))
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
        mode = "替换原有全部标注" if self._overwrite_json.get() else "保留已有标注，追加预测"
        paths = self._choose_image_scope("批量推理", detail=f"写入图片旁的同名 JSON。{mode}。",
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
        if self._has_label_source() and not self._uses_sibling_json():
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
        if retry:
            config = self._inference_request_config
        else:
            try:
                conf, iou = float(self._conf_value.get()), float(self._iou_value.get())
                if not (0 <= conf <= 1 and 0 <= iou <= 1):
                    raise ValueError
            except ValueError:
                self._show_inference_error("推理参数无效", "置信度和 IoU 均须为 0 到 1 之间的数字。")
                return
            config = replace(config, conf_threshold=conf, iou_threshold=iou,
                             overwrite_json=self._overwrite_json.get(),
                             resize_method="pillow" if self._resize_choice.current() == 1 else "opencv")
        if config.overwrite_json and not messagebox.askyesno(
                "确认标签覆盖", f"将推理 {len(paths)} 张图片，用预测替换同名 JSON 的全部标注（含 ROI 外标注）。"
                "没有检出目标时会清空标注。此操作不生成备份。继续吗？",
                parent=self.root, default="no"):
            return
        if not self._resolve_pending_edits():
            return
        self._inference_request_config = config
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
            session.config = config
            if not batch:
                payload = None
                if not cancel.is_set():
                    size, shapes = session.predict(paths[0], roi)
                    target = save_prediction(paths[0], size, shapes, config)
                    payload = (paths[0], read_prediction(target)[0])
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
            status = f"{Path(path).name} · 已保存 {len(shapes)} 个预测目标"
            status += f"\n已保存：{prediction_path(path)}"
        self._inference_status.set(status)
        self._refresh_inference_buttons()
        self.log_label(status)
        # 底部进度条置完成态（100 后自动归零），首行作为摘要
        self.set_busy(f"[推理] {status.splitlines()[0]}", 100)
        if self._current_module in self.IMAGE_SECTIONS:
            self.render_image()

    def _overwrite_predictions(self):
        if self._move_cancel is not None or self._prediction_exporting or self._inference_cancel is not None:
            self.notify_flow("[标签覆盖] 请等待当前任务结束")
            return
        self._sync_label_store_config()
        if not self._has_label_source() and not self._uses_sibling_json():
            self.notify_flow("[标签覆盖] 请先导入人工标签目录和类别表")
            self.show_label_import()
            return
        paths = self._choose_image_scope(
            "写入人工标签", prefer_current=True, action_label="下一步",
            detail="用每张图已保存的模型预测替换整张图的人工标签。缺少预测或结果为空时跳过。"
                   "若使用 ROI 推理，区域外的原标签也会被替换。")
        if not paths:
            return
        coco = self.label_store.effective_format() == "coco"
        target = (self.coco_file_var.get() or self.label_store.coco_file) if coco else self.label_dir_var.get()
        if not messagebox.askyesno("确认标签覆盖",
                f"所选 {len(paths)} 张图片\n目标：{target}\n\n将按类别名称匹配并替换人工标签。"
                "此操作不生成备份。继续吗？", parent=self.root, default="no"):
            return
        if not self._resolve_pending_edits():
            return
        dialog = tk.Toplevel(self.root)
        dialog.title("标签覆盖")
        dialog.transient(self.root)
        progress = ttk.Label(dialog, text="正在读取预测…", width=40)
        progress.pack(padx=16, pady=12)
        stop = Event()
        dialog.protocol("WM_DELETE_WINDOW", stop.set)
        ttk.Button(dialog, text="停止", command=stop.set).pack(pady=(0, 12))
        dialog.grab_set()
        dialog.focus_set()
        claimed_targets = set()
        failures = []
        written = set()
        skipped = 0

        def claim_target(file):
            if file in claimed_targets:
                if not coco and file.name != ".annotation_types.json":
                    raise ValueError(f"多张图片对应同一个标签文件，已跳过：{file}")
                return
            claimed_targets.add(file)

        def step(index):
            nonlocal skipped
            if stop.is_set() or index == len(paths):
                dialog.destroy()
                return
            path = paths[index]
            try:
                if self._overwrite_one_prediction(path, claim_target):
                    written.add(path)
                else:
                    skipped += 1
            except Exception as exc:
                failures.append((path, str(exc)))
                logging.getLogger("image_browser").exception("标签覆盖失败：%s", path)
            progress.configure(text=f"已处理 {index+1}/{len(paths)} · 写入 {len(written)} · 失败 {len(failures)}")
            dialog.after(1, step, index + 1)

        dialog.after(1, step, 0)
        self.root.wait_window(dialog)
        if self._closing:
            return
        if written:
            if self._edit_path in written:
                self._edit_undo.clear()
                self._focus_shape = self._edit_sel = None
            if self._class_filter_images_var.get():
                self._rebuild_class_to_paths_index_async()
            else:
                self._class_to_paths.clear()
            self.render_image()
        pending = len(paths) - len(written) - skipped - len(failures)
        status = f"标签覆盖 · 写入 {len(written)} · 跳过 {skipped} · 失败 {len(failures)} · 未处理 {pending}"
        self._inference_status.set(status)
        self.notify_flow(status)
        if failures:
            self._show_task_failures("标签覆盖失败明细", failures)

    def _overwrite_one_prediction(self, path, claim_target):
        source = prediction_path(path)
        if not source.is_file():
            return False
        if not prediction_matches_image(source, Path(path)):
            if source == Path(path).with_suffix(".json"):
                return False
            raise ValueError("预测文件与当前图片不匹配")
        shapes, _ = read_prediction(source)
        with Image.open(path) as image:
            size = image.size
        store = self.label_store
        store.load_for_image(path, size, include_hidden=True)
        for shape in shapes:
            if self._uses_sibling_json() and shape.class_name not in store.classes:
                store.class_id_for_name(shape.class_name)
            if store.classes.count(shape.class_name) != 1:
                raise ValueError(f"人工类别缺失或重名：{shape.class_name}")
            shape.class_id = store.classes.index(shape.class_name)
            shape.confidence = None
            shape.metadata = {k: v for k, v in shape.metadata.items() if k not in {"coco_annotation", "score", "id"}}
        if self._uses_sibling_json():
            from dataclasses import replace as replace_shape
            shapes = [replace_shape(shape, confidence=None,
                                    metadata={k: v for k, v in shape.metadata.items()
                                              if k not in {"coco_annotation", "score", "id"}})
                      for shape in shapes]
        target = self._write_gt_shapes(path, size, shapes, claim_target)
        store._label_cache.pop(path, None)
        store._source_by_image[path] = target
        self._label_cache.pop(path, None)
        return True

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
