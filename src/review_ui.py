"""Compact annotation review, bounded viewport rendering and task lifecycle."""
from __future__ import annotations
import copy
import json
import time
import threading
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
from PIL import ImageTk
from .annotation_formats import bounds
from .label_import import check_yolo_directory, read_class_names
from .latest_worker import LatestWorker
from .recovery import DraftStore
from .review_support import shape_key, compare_shapes, viewport_spec, render_viewport


class ReviewUIMixin:
    def _init_review_ui(self):
        self._render_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="Viewport")
        self._viewport_pending = None
        self._viewport_future = None
        self._viewport_key = None
        self._viewport_requested = None
        self._interaction_after = None
        self._sharp_after = None
        self._review_signature = None
        self._comparison_worker = LatestWorker("AnnotationComparison")
        self._comparison_ticket = 0
        self._comparison_pending = False
        self._reviewed = set()
        self._review_confirmed = set()
        self._review_deferred = set()
        self._review_queue = None
        self._review_after = None
        self._review_pass_finished = False
        self._background_futures = set()
        self._image_cache_lock = threading.Lock()
        self._draft_seen = set()
        self._draft_after = None
        self._heartbeat_time = time.monotonic()
        self._heartbeat_stop = threading.Event()
        self.root.report_callback_exception = self._report_ui_error
        self._heartbeat_after = self.root.after(500, self._heartbeat)
        self._watchdog_warned = False
        self._watchdog_visible = self.root.state() != "withdrawn"
        threading.Thread(target=self._watch_ui, daemon=True, name="UIWatchdog").start()
        self._edit_undo = deque(self._edit_undo, maxlen=30)

    def _cache_loaded_image(self, path, image):
        # A byte budget is essential: six 8K images still consume hundreds of MB.
        with self._image_cache_lock:
            self._image_cache[path] = image
            self._image_cache.move_to_end(path)
            budget = 256 * 1024 * 1024
            def size():
                return sum(im.width * im.height * len(im.getbands()) for im in self._image_cache.values())
            while len(self._image_cache) > 1 and (len(self._image_cache) > self._cache_max or size() > budget):
                self._image_cache.popitem(last=False)
        # Eviction drops ownership; workers/current viewport may still hold a reference.

    def _overlay_item(self, key, kind, coords, **options):
        pool = getattr(self,"_overlay_pool",None)
        if pool is None: self._overlay_pool=pool={}
        item = pool.get(key)
        if item is None:
            item = getattr(self.canvas,"create_"+kind)(*coords,**options)
            pool[key] = item
        else:
            self.canvas.coords(item,*coords)
            self.canvas.itemconfigure(item,**options)
        self._overlay_used.add(key)
        return item

    def _prune_overlay_items(self):
        pool=getattr(self,"_overlay_pool",{})
        for key in list(pool):
            if key not in self._overlay_used:
                self.canvas.delete(pool.pop(key))

    def _init_recovery(self, root):
        self._draft_store = DraftStore(root)

    def _draft_source(self):
        return self.coco_file_var.get() or self.label_dir_var.get()

    def _queue_recovery_draft(self):
        if not self._edit_dirty or not self._edit_path or not hasattr(self,"_draft_store"): return
        if self._edit_drag: return
        shapes = list(self._edit_shapes)+list(self._cur_extra_shapes)
        signature = (self._edit_path,self._draft_source(),repr(shapes))
        if signature == getattr(self,"_last_draft_signature",None): return
        self._last_draft_signature = signature
        self._draft_store.save(self._edit_path,self._draft_source(),shapes)

    def _offer_recovery_draft(self, path):
        if not hasattr(self,"_draft_store") or self._edit_dirty: return
        key = (path,self._draft_source())
        if key in self._draft_seen: return
        self._draft_seen.add(key)
        try:
            shapes = self._draft_store.load(*key)
        except (OSError,ValueError,TypeError,KeyError) as exc:
            self.notify_flow(f"[恢复] 草稿读取失败：{exc}");return
        if shapes is None: return
        answer=messagebox.askyesnocancel("恢复未保存标注", "发现此图片的未保存草稿。是否恢复？\n是：恢复到编辑区；否：删除草稿；取消：暂时保留草稿。",parent=self.root)
        if answer is None: return
        if not answer:
            self._draft_store.clear(*key);return
        self._push_edit_undo()
        for shape in shapes:
            shape.class_id=self.label_store.class_id_for_name(shape.class_name)
        self._edit_shapes=[s for s in shapes if s.kind in self.EDITABLE_KINDS]
        self._cur_extra_shapes=[s for s in shapes if s.kind not in self.EDITABLE_KINDS]
        self._edit_dirty=True
        self._sync_class_filter()
        self.render_image()
        self.notify_flow("[恢复] 草稿已恢复，请核对后保存")

    def _refresh_context_actions(self):
        review_actions = getattr(self, "_review_actions", None)
        if review_actions is not None:
            path = (self.image_paths[self.current_index]
                    if 0 <= self.current_index < len(self.image_paths) else "")
            visible = bool(path and self._has_predictions_for(path))
            if visible and not review_actions.winfo_manager():
                review_actions.pack(fill="x", pady=(0, 6))
            elif not visible and review_actions.winfo_manager():
                review_actions.pack_forget()
        focus = self._focus_shape
        prediction = focus is not None and any(focus is s for s in self._cur_pred_shapes)
        for attr,visible in (("_accept_prediction_button",prediction),
                             ("_defer_review_button",focus is not None and self._needs_review(focus)),
                             ("_confirm_review_button",focus is not None and self._needs_review(focus))):
            button=getattr(self,attr,None)
            if button:
                if visible and not button.winfo_manager():
                    if attr == "_accept_prediction_button":
                        button.pack(fill="x", pady=(5, 0), before=self._accept_image_predictions_button)
                    else:
                        button.pack(side="left",padx=4)
                elif not visible and button.winfo_manager(): button.pack_forget()
        cancel=getattr(self,"_cancel_scan_button",None)
        if cancel:
            visible=bool(getattr(self,"_scan_active",False) or getattr(self,"_label_scan_active",False)
                         or getattr(self,"_import_active",False) or getattr(self,"_class_index_building",False)
                         or getattr(self,"_review_queue",None) is not None)
            if visible and not cancel.winfo_manager(): cancel.pack(side="right",padx=6)
            elif not visible and cancel.winfo_manager(): cancel.pack_forget()

    def _cancel_current_scan(self):
        self._dir_scan_token += 1
        self._label_scan_id += 1
        self._scan_active=self._label_scan_active=self._import_active=False
        # 类别筛选索引构建也一并中止（token 失效，worker 自行退出）
        self._class_index_token = getattr(self, "_class_index_token", 0) + 1
        self._class_index_building = False
        self._review_queue = None
        if self._review_after is not None:
            try:
                self.root.after_cancel(self._review_after)
            except tk.TclError:
                pass
            self._review_after = None
        self._refresh_context_actions()
        if getattr(self, "_import_cancel", None): self._import_cancel.set()
        # 批量推理后台任务也一并请求停止（处理完当前一张后退出）
        if getattr(self, "_inference_cancel", None) is not None: self._inference_cancel.set()
        self.set_busy("[取消] 已停止异常查找 / 扫描 / 导入", 100)

    def _heartbeat(self):
        if self._closing: return
        if self._watchdog_warned:
            self._watchdog_warned = False
            self.notify_flow("[提示] 界面已恢复响应；如反复卡顿可查看运行日志")
        self._heartbeat_time = time.monotonic()
        self._queue_recovery_draft()
        if hasattr(self,"_draft_store") and self._draft_store.last_error:
            self.notify_flow(f"[恢复] 草稿保存失败：{self._draft_store.last_error}")
            self._draft_store.last_error = None
            self._last_draft_signature = None
        self._refresh_context_actions()
        self._heartbeat_after = self.root.after(500, self._heartbeat)

    def _watch_ui(self):
        while not self._heartbeat_stop.wait(1):
            if time.monotonic()-self._heartbeat_time > 8 and not self._watchdog_warned:
                self._watchdog_warned = True
                # No Tk calls from the monitoring thread.
                import logging
                logging.getLogger(__name__).warning("界面超过 8 秒未响应")
                if self._watchdog_visible:
                    self._show_unresponsive_notice()

    def _show_unresponsive_notice(self):
        # Independent native dialog still works when Tk's UI thread is blocked.
        import sys
        if sys.platform == "win32":
            def notice():
                try:
                    import ctypes
                    ctypes.windll.user32.MessageBoxW(None,
                        "程序响应较慢，正在等待当前操作完成。\n请稍候，恢复后可取消扫描或导入。\n如持续无响应，可结束程序；未保存的修改可能丢失。",
                        "图片浏览器 · 响应提示", 0x40 | 0x1000)
                except Exception:
                    pass
            threading.Thread(target=notice, daemon=True, name="ResponseNotice").start()

    def _report_ui_error(self, exc_type, value, tb):
        import logging
        logging.getLogger(__name__).error("界面操作失败", exc_info=(exc_type,value,tb))
        self._show_task_error(str(value))

    def _show_task_error(self, message):
        if self._closing: return
        self.notify_flow(f"[错误] {message}")
        messagebox.showerror("操作未完成", f"{message}\n\n当前未保存标注仍保留，可重试或查看运行日志。", parent=self.root)

    def _push_edit_undo(self):
        if not isinstance(self._edit_undo, deque):
            self._edit_undo = deque(self._edit_undo, maxlen=30)
        self._edit_undo.append(self._edit_snapshot())

    def _schedule_interaction_render(self):
        if self._closing: return
        self._viewport_fast = True
        if self._interaction_after is None:
            self._interaction_after = self.root.after(16, self._interaction_render)
        if self._sharp_after is not None:
            self.root.after_cancel(self._sharp_after)
        self._sharp_after = self.root.after(150, self._sharp_render)

    def _interaction_render(self):
        self._interaction_after = None
        self.render_image()

    def _sharp_render(self):
        self._sharp_after = None
        self._viewport_fast = False
        self.render_image()

    def _request_viewport(self, path, original_size):
        if not hasattr(self, "_render_executor") or self._closing: return
        spec = viewport_spec(self.current_image.size, original_size, self.zoom,
                             (self.pan_x,self.pan_y),
                             (max(1,self.canvas.winfo_width()),max(1,self.canvas.winfo_height())))
        if spec is None:
            self._viewport_requested = None
            if self._canvas_image_id is not None:
                self.canvas.itemconfigure(self._canvas_image_id, state="hidden")
            return
        key = (path,id(self.current_image),spec,bool(getattr(self,"_viewport_fast",False)))
        self._viewport_requested = key
        if key == self._viewport_key:
            if self._canvas_image_id is not None:
                self.canvas.itemconfigure(self._canvas_image_id, state="normal")
            return
        request = (key, self.current_image, spec, bool(getattr(self,"_viewport_fast",False)))
        self._viewport_pending = request
        # Exactly one active job plus one replaceable latest request.
        if self._viewport_future is None:
            self._start_viewport_job()

    def _start_viewport_job(self):
        if self._closing or self._viewport_pending is None: return
        key,image,spec,fast = self._viewport_pending
        self._viewport_pending = None
        def work():
            try:
                display = render_viewport(image,spec,fast)
                if self._closing:
                    display.close()
                    return
                self.task_queue.put(("viewport_ready",(key,spec,display,None)))
            except Exception as exc:
                if not self._closing:
                    self.task_queue.put(("viewport_ready",(key,spec,None,str(exc))))
        self._viewport_future = self._render_executor.submit(work)

    def _apply_viewport_result(self, result):
        try:
            self._display_viewport_result(result)
        except tk.TclError as exc:
            if not self._closing:
                self._show_viewport_error(str(exc))
        finally:
            if result[2] is not None:
                result[2].close()
            if self._viewport_pending and self._viewport_pending[0] == self._viewport_key:
                self._viewport_pending = None
            self._start_viewport_job()

    def _display_viewport_result(self, result):
        key,spec,display,error = result
        self._viewport_future = None
        if key == self._viewport_requested and not self._closing:
            if error:
                self._show_viewport_error(error)
            else:
                self.canvas.delete("loading_hint")
                self.tk_image = ImageTk.PhotoImage(display, master=self.root)
                x,y=spec[0]
                if self._canvas_image_id is None:
                    self._canvas_image_id=self.canvas.create_image(x,y,anchor="nw",image=self.tk_image)
                else:
                    self.canvas.coords(self._canvas_image_id,x,y)
                    self.canvas.itemconfigure(self._canvas_image_id,image=self.tk_image,state="normal")
                self.canvas.tag_lower(self._canvas_image_id)
                self._viewport_key=key

    def _show_viewport_error(self, error):
        self._viewport_key = None
        already_visible = self.canvas.find_withtag("viewport_error")
        self.canvas.delete("loading_hint")
        self.canvas.create_text(self.canvas.winfo_width() // 2, self.canvas.winfo_height() // 2,
                                text="图片显示失败，请按 F 重新适应窗口或切换图片",
                                fill="#ffffff", tags=("loading_hint", "viewport_error"))
        if not already_visible:
            self.notify_flow(f"[图片] 渲染失败：{error}")

    def _update_review_comparison(self, gt, pred, path):
        # 当前图片的两层都有框时，才比较差异并标红。
        signature=(path,self.label_dir_var.get(),
                   tuple((id(s),shape_key(s)) for s in gt),tuple((id(s),shape_key(s)) for s in pred))
        if signature != self._review_signature:
            self._review_signature=signature
            self._reviewed.clear()
            self._comparison_ticket += 1
            ticket = self._comparison_ticket
            self._review_abnormal,self._review_pairs=set(),{}
            self._comparison_worker.invalidate()
            self._comparison_pending = False
            if gt and pred:
                # Small comparisons stay immediate; expensive collections use snapshots.
                if len(gt)*len(pred) <= 64:
                    self._review_abnormal,self._review_pairs=compare_shapes(gt,pred)
                else:
                    self._comparison_pending = True
                    original_gt, original_pred = list(gt), list(pred)
                    snapshot_gt,snapshot_pred = copy.deepcopy(gt),copy.deepcopy(pred)
                    def compare(valid):
                        if not valid(): return
                        bad,pairs=compare_shapes(snapshot_gt,snapshot_pred)
                        mapping={id(a):b for a,b in zip(snapshot_gt+snapshot_pred,original_gt+original_pred)}
                        abnormal={id(mapping[key]) for key in bad}
                        mapped_pairs={id(mapping[key]):mapping[id(other)] for key,other in pairs.items()}
                        if valid() and not self._closing:
                            self.task_queue.put(("review_ready",(ticket,abnormal,mapped_pairs)))
                    self._comparison_worker.submit(compare)
        if self._review_queue is not None:
            self._schedule_review_advance()

    def _apply_review_result(self, payload):
        ticket,abnormal,pairs=payload
        if ticket != self._comparison_ticket: return
        self._review_abnormal,self._review_pairs=abnormal,pairs
        self._comparison_pending = False
        self.render_image()

    def _needs_review(self, shape):
        return (id(shape) in getattr(self, "_review_abnormal", set())
                and id(shape) not in self._reviewed and self._review_key(shape) not in self._review_confirmed)

    def _review_key(self, shape):
        prediction = any(shape is other for other in self._cur_pred_shapes)
        other = getattr(self, "_review_pairs", {}).get(id(shape))
        return (self._edit_path, self._draft_source(), self.pred_label_dir_var.get(),
                prediction, shape_key(shape), shape_key(other) if other is not None else None)

    def _next_review_issue(self, continuing=False):
        if self._review_queue is None:
            if not (self._has_label_source() and (self.pred_label_dir_var.get() or self._prefer_model_predictions)):
                self.notify_flow("[复核] 请先加载人工标签与预测")
                return
            if not continuing and self._review_pass_finished:
                self._review_deferred.clear()
            self._review_pass_finished = False
            if self._library_filter_after is not None:
                self._apply_library_filter()
            indices = list(self._navigation_indices())
            split = next((i for i, index in enumerate(indices) if index > self.current_index), len(indices))
            self._review_queue = deque(self.image_paths[index] for index in indices[split:] + indices[:split]
                                       if index != self.current_index)
            if not continuing:
                self.notify_flow(f"[复核] 正在当前列表中查找下一处异常，共检查最多 {len(self._review_queue) + 1} 张；命中后停止，可随时取消")
        self._schedule_review_advance()

    def _schedule_review_advance(self):
        if self._review_after is None:
            self._review_after = self.root.after_idle(self._advance_review)

    def _advance_review(self):
        self._review_after = None
        if self._review_queue is None or self._current_module not in self.IMAGE_SECTIONS:
            return
        if self._image_loading or self._comparison_pending:
            return
        shapes = [shape for shape in self._cur_pred_shapes + self._cur_gt_shapes
                  if self._needs_review(shape) and self._review_key(shape) not in self._review_deferred]
        if shapes:
            current = next((i for i, shape in enumerate(shapes) if shape is self._focus_shape), -1)
            if current + 1 < len(shapes):
                self._focus_shape = shapes[current + 1]
                self._edit_sel = None
                self._review_queue = None
                self.labels_visible.set(True)
                self.show_gt_var.set(True)
                self.show_pred_var.set(True)
                self._center_on_shape(self._focus_shape)
                self.render_image()
                return
        while self._review_queue:
            path = self._review_queue.popleft()
            index = self._library_path_indices.get(path)
            if index is not None:
                if not self._navigate_to(index, review=True):
                    self._review_queue = None
                return
        self._review_queue = None
        self._review_pass_finished = True
        self._focus_shape = None
        self.render_image()
        self.notify_flow("[复核] 本轮没有更多待复核项，暂缓项仍可再次检查")

    def _defer_review(self):
        shape = self._focus_shape
        if shape is not None and self._needs_review(shape):
            self._review_deferred.add(self._review_key(shape))
            other = self._review_pairs.get(id(shape))
            if other is not None:
                self._review_deferred.add(self._review_key(other))
            self._next_review_issue(continuing=True)

    def _confirm_review(self):
        shape=self._focus_shape
        if shape is None: return
        self._reviewed.add(id(shape))
        self._review_confirmed.add(self._review_key(shape))
        other=getattr(self,"_review_pairs",{}).get(id(shape))
        if other is not None:
            self._reviewed.add(id(other))
            self._review_confirmed.add(self._review_key(other))
        self.render_image()
        self._next_review_issue(continuing=True)

    def _accept_prediction(self):
        if self._move_cancel is not None:
            self.notify_flow("[标注] 请等待图片转移结束后再修改标注")
            return
        shape=self._focus_shape
        if shape is None or not any(shape is s for s in self._cur_pred_shapes):
            self.notify_flow("[标注] 请先选择一个预测框")
            return
        # A configured output source prevents silently writing into prediction data.
        if not self._has_label_source():
            self.notify_flow("[标注] 请先导入人工标签目录作为保存位置")
            self.show_label_import()
            return
        self._push_edit_undo()
        advance = id(shape) in self._review_abnormal
        self._review_confirmed.discard(self._review_key(shape))
        other = self._review_pairs.get(id(shape))
        if other is not None:
            self._review_confirmed.discard(self._review_key(other))
        accepted=copy.deepcopy(shape)
        accepted.class_id=self.label_store.class_id_for_name(shape.class_name)
        accepted.confidence=None
        accepted.metadata={k:v for k,v in accepted.metadata.items()
                           if k not in {"coco_annotation","score","id"}}
        self._edit_shapes.append(accepted)
        self._edit_sel=self._focus_shape=accepted
        self._edit_dirty=True
        self._sync_class_filter()
        self.render_image()
        if advance:
            self._next_review_issue(continuing=True)

    def _accept_image_predictions(self):
        """把当前图片的整组预测框作为人工标注，替换本图现有人工目标。"""
        if self._move_cancel is not None or self._inference_cancel is not None:
            self.notify_flow("[整图采纳] 请等待图片转移或推理任务结束")
            return
        if not 0 <= self.current_index < len(self.image_paths):
            self.notify_flow("[整图采纳] 请先选择图片")
            return
        if not self._has_label_source():
            self.notify_flow("[整图采纳] 请先设置人工标签保存位置")
            self.show_label_import()
            return

        path = self.image_paths[self.current_index]
        has_model_file = self._using_model_predictions(path)
        has_external_file = self.pred_store.get_source_path(path) is not None
        if not has_model_file and not has_external_file:
            self.notify_flow("[整图采纳] 当前图片没有可用的已保存预测标签")
            return

        predictions = list(self._cur_pred_shapes)
        if not messagebox.askyesno(
                "整图采纳预测",
                f"将用当前图片的 {len(predictions)} 个预测目标替换全部人工标签"
                f"（当前 {len(self._edit_shapes) + len(self._cur_extra_shapes)} 个）。\n\n"
                "操作后可用撤销恢复原人工目标。继续吗？",
                parent=self.root, default="no"):
            return
        if not self._resolve_pending_edits():
            return

        accepted = []
        for shape in predictions:
            if self._uses_sibling_json() and shape.class_name not in self.label_store.classes:
                self.label_store.class_id_for_name(shape.class_name)
            if self.label_store.classes.count(shape.class_name) != 1:
                self.notify_flow(f"[整图采纳] 人工类别缺失或重名：{shape.class_name}")
                return
            item = copy.deepcopy(shape)
            item.class_id = self.label_store.classes.index(shape.class_name)
            item.confidence = None
            item.metadata = {key: value for key, value in item.metadata.items()
                             if key not in {"coco_annotation", "score", "id"}}
            accepted.append(item)

        self._push_edit_undo()
        self._edit_shapes = accepted
        self._cur_extra_shapes = []
        self._edit_sel = self._focus_shape = None
        self._edit_dirty = True
        self._review_queue = None
        if self._review_after is not None:
            try:
                self.root.after_cancel(self._review_after)
            except tk.TclError:
                pass
            self._review_after = None
        self._sync_class_filter()
        self.render_image()
        self.notify_flow(f"[整图采纳] 已将 {len(accepted)} 个预测目标替换为人工目标；按 Ctrl+S 保存，必要时可撤销")

    def _pick_canvas_shape(self, x, y):
        import cv2
        import numpy as np
        hits=self.canvas.find_overlapping(x-4,y-4,x+4,y+4)
        candidates=[]
        for item in reversed(hits):
            shape=self._shape_item_map.get(item)
            if shape is not None and not any(shape is s for s in candidates): candidates.append(shape)
        for source,enabled in ((self._edit_shapes,self.show_gt_var.get()),
                               (self._cur_pred_shapes,self.show_pred_var.get())):
            if not enabled or not self.labels_visible.get(): continue
            for shape in reversed(source):
                if self.label_store.active_classes is not None and shape.class_id not in self.label_store.active_classes: continue
                if len(shape.points)<3 or any(shape is s for s in candidates): continue
                polygon=np.asarray([self._editor_to_canvas(p) for p in shape.points],np.float32)
                if cv2.pointPolygonTest(polygon,(float(x),float(y)),False)>=0: candidates.append(shape)
        previous=getattr(self,"_last_pick",None)
        index=0
        if previous and abs(previous[0]-x)<5 and abs(previous[1]-y)<5:
            current=next((i for i,s in enumerate(candidates) if s is self._focus_shape),-1)
            index=(current+1)%len(candidates) if candidates else 0
        self._last_pick=(x,y)
        return candidates[index] if candidates else None

    def _center_on_shape(self, shape):
        if not self.current_image: return
        x,y,r,b=bounds(shape.points)
        path=self.image_paths[self.current_index]
        w,h=self._original_sizes.get(path,self.current_image.size)
        self.pan_x=self.canvas.winfo_width()/2-(x+r)/2*w*self.zoom
        self.pan_y=self.canvas.winfo_height()/2-(y+b)/2*h*self.zoom

    def _reset_review_dataset(self):
        self._review_signature=None
        self._comparison_ticket += 1
        self._comparison_worker.invalidate()
        self._reviewed.clear()
        self._review_confirmed.clear()
        self._review_deferred.clear()
        self._review_queue = None
        self._review_pass_finished = False
        self._draw_class_id=None
        self._viewport_requested=None
        self._viewport_key=None
        self._viewport_pending=None
        self._edit_undo=deque(maxlen=30)
        self._edit_sel=self._focus_shape=None
        self._edit_dirty=False
        self._edit_path=""
        for var in self.class_vars.values(): var.set(True)
        self.label_store.active_classes=None
        self._label_cache.clear()
        self.label_store._label_cache.clear()
        self.pred_store._label_cache.clear()

    def _release_review_resources(self):
        if self._review_after is not None:
            self.root.after_cancel(self._review_after)
            self._review_after = None
        self._heartbeat_stop.set()
        self._comparison_worker.close()
        if hasattr(self, "_draft_store"): self._draft_store.close()
        self._viewport_requested=None
        self._viewport_pending=None
        for name in ("_interaction_after","_sharp_after","_heartbeat_after"):
            value=getattr(self,name,None)
            if value:
                try: self.root.after_cancel(value)
                except tk.TclError: pass
        for future in list(self._background_futures): future.cancel()
        self._render_executor.shutdown(wait=False,cancel_futures=True)
        self._edit_undo.clear()
        self._edit_shapes.clear()
        self._cur_pred_shapes.clear()
        self._reviewed.clear()
        self.label_store._label_cache.clear()
        self.pred_store._label_cache.clear()
        if getattr(self,"_import_cancel",None): self._import_cancel.set()
        self._viewport_key=None
        self.label_store._labelme_documents.clear()
        self.pred_store._labelme_documents.clear()
        self.thumb_refs.clear()
        self.dedupe_groups.clear()
        self._dedupe_task_states.clear()
        self._workspace_browse_state = None
        self.current_image=None
        self.tk_image=None
        while not self.task_queue.empty():
            try:
                kind,payload=self.task_queue.get_nowait()
                if kind=="viewport_ready" and payload[2] is not None: payload[2].close()
            except Exception: break

    def show_label_import(self):
        current_classes = "使用当前类别表"
        dialog=tk.Toplevel(self.root)
        dialog.title("导入标签")
        dialog.transient(self.root)
        dialog.grab_set()
        frame=ttk.Frame(dialog,padding=16)
        frame.pack(fill="both",expand=True)
        source=tk.StringVar(value="人工标注")
        location=tk.StringVar()
        class_file=tk.StringVar(value=self.classes_file_var.get())
        ttk.Label(frame,text="标签来源").grid(row=0,column=0,sticky="w",pady=6)
        ttk.Combobox(frame,textvariable=source,values=["人工标注","预测结果"],state="readonly",width=18).grid(row=0,column=1,sticky="w")
        ttk.Label(frame,text="标签位置").grid(row=1,column=0,sticky="w",pady=6)
        ttk.Entry(frame,textvariable=location,width=48).grid(row=1,column=1,columnspan=2,sticky="ew")
        def choose_folder():
            path=filedialog.askdirectory(parent=dialog,title="选择标签目录")
            if path:
                location.set(path)
                candidate=Path(path)/"classes.txt"
                if candidate.is_file(): class_file.set(str(candidate))
        def choose_json():
            path=filedialog.askopenfilename(parent=dialog,title="选择 COCO / LabelMe JSON",filetypes=[("JSON","*.json")])
            if path: location.set(path)
        buttons=ttk.Frame(frame);buttons.grid(row=2,column=1,columnspan=2,sticky="e",pady=5)
        ttk.Button(buttons,text="选择目录",command=choose_folder).pack(side="left",padx=4)
        ttk.Button(buttons,text="选择 JSON",command=choose_json).pack(side="left")
        ttk.Label(frame,text="类别表").grid(row=3,column=0,sticky="w",pady=6)
        choices=[current_classes] if self.label_store.classes else []
        combo=ttk.Combobox(frame,textvariable=class_file,values=choices+list(self._classes_file_history),width=40)
        combo.grid(row=3,column=1,sticky="ew")
        if self.label_store.classes and not class_file.get(): class_file.set(current_classes)
        def choose_classes():
            path=filedialog.askopenfilename(parent=dialog,title="选择类别文件",filetypes=[("类别文本","*.txt")])
            if path: class_file.set(path)
        ttk.Button(frame,text="导入类别…",command=choose_classes).grid(row=3,column=2,padx=(6,0))
        preview=tk.StringVar()
        def update_preview(*_):
            selection=class_file.get()
            try:
                names=self.label_store.classes if selection==current_classes else read_class_names(selection) if selection else []
                preview.set(f"{len(names)} 个类别："+"；".join(f"{i}={n}" for i,n in enumerate(names[:5])))
            except (OSError, UnicodeError): preview.set("请选择有效类别文件，或使用当前类别表")
        class_file.trace_add("write",update_preview);update_preview()
        ttk.Label(frame,textvariable=preview,wraplength=460,style="Hint.TLabel").grid(row=4,column=0,columnspan=3,sticky="w",pady=6)
        ttk.Label(frame,text="YOLO 需要类别表；LabelMe / COCO 自动读取类别名称。",style="Hint.TLabel").grid(row=5,column=0,columnspan=3,sticky="w")
        status=tk.StringVar()
        ttk.Label(frame,textvariable=status,wraplength=460).grid(row=6,column=0,columnspan=3,sticky="w",pady=6)
        progress = ttk.Progressbar(frame)
        progress.grid(row=7, column=0, columnspan=3, sticky="ew")
        progress.grid_remove()

        def start():
            path = Path(location.get())
            if not location.get() or not path.exists():
                status.set("请选择有效标签目录或 JSON 文件")
                return
            source_value = source.get()
            existing_names = list(self.label_store.classes)
            selection = class_file.get()
            selected_file = Path(selection) if selection and selection != current_classes else None
            try:
                names = read_class_names(selected_file) if selected_file else existing_names if selection else []
            except (OSError, UnicodeError) as exc:
                status.set(str(exc))
                return

            cancelled = self._import_cancel = threading.Event()
            self._import_active = True
            self._refresh_context_actions()
            status.set("正在查找标签文件…")
            progress.configure(mode="indeterminate", maximum=100, value=0)
            progress.grid()
            progress.start()
            apply_btn.configure(state="disabled")

            def show_progress(checked, total):
                if cancelled.is_set() or not dialog.winfo_exists():
                    return
                if total is None:
                    status.set(f"正在查找标签文件，已找到 {checked:,} 个…")
                    return
                if str(progress.cget("mode")) == "indeterminate":
                    progress.stop()
                progress.configure(mode="determinate", maximum=max(total, 1), value=checked)
                status.set(f"正在检查标签文件  {checked:,} / {total:,}" if total else "未找到需要检查的 YOLO 标签文件")

            def finish(count, error):
                if self._closing or not dialog.winfo_exists():
                    return
                self._import_active = False
                self._refresh_context_actions()
                progress.stop()
                progress.grid_remove()
                apply_btn.configure(state="normal")
                if cancelled.is_set():
                    status.set("已取消标签导入")
                elif error:
                    status.set(error)
                else:
                    status.set("正在应用标签…")
                    self._finish_label_import(dialog, path, source_value, selected_file, names, count, status)

            def validate():
                last_report = 0
                last_total = None

                def report(checked, total):
                    nonlocal last_report, last_total
                    now = time.monotonic()
                    if total != last_total or checked == total or now - last_report >= 0.15:
                        self.task_queue.put(("label_import_update", (show_progress, checked, total)))
                        last_report, last_total = now, total

                count, error = 0, None
                try:
                    if path.is_dir():
                        count = check_yolo_directory(path, selected_file, len(names), cancelled, report)
                    if source_value == "预测结果" and names and existing_names and names != existing_names:
                        raise ValueError("预测类别表与人工类别表不一致，请先统一类别 ID 与名称对应关系")
                except Exception as exc:
                    error = str(exc)
                self.task_queue.put(("label_import_update", (finish, count, error)))

            self._run_thread(validate)
        def cancel():
            self._import_active=False
            self._refresh_context_actions()
            if getattr(self,"_import_cancel",None): self._import_cancel.set()
            progress.stop()
            dialog.destroy()
        bottom=ttk.Frame(frame);bottom.grid(row=8,column=0,columnspan=3,sticky="e",pady=(8,0))
        ttk.Button(bottom,text="取消",command=cancel).pack(side="left",padx=6)
        apply_btn=ttk.Button(bottom,text="导入",command=start);apply_btn.pack(side="left")
        dialog.protocol("WM_DELETE_WINDOW",cancel)
        dialog.bind("<Escape>",lambda _:cancel())

    def _finish_label_import(self, dialog, path, source, selected_file, names, count, status):
        if not self._resolve_pending_edits():
            status.set("已暂停导入，请先处理未保存的标注")
            return
        if names:
            self.label_store.classes=list(names)
            if selected_file:
                self.classes_file_var.set(str(selected_file))
                self._add_classes_file_history(str(selected_file))
        if source=="人工标注":
            if not self._activate_annotation_source(path, use_selected_classes=bool(names)):
                status.set("未能应用标签，请检查标签位置及格式")
                return
        else:
            try:
                if path.is_file():
                    data=json.loads(path.read_text(encoding="utf-8-sig"))
                    if all(k in data for k in ("images","annotations","categories")):
                        self.pred_store.load_coco(str(path))
                        self.pred_label_dir_var.set(str(path))
                    elif isinstance(data.get("shapes"),list):
                        self.pred_label_dir_var.set(str(path.parent))
                    else: raise ValueError("请选择有效 COCO / LabelMe JSON")
                else: self.pred_label_dir_var.set(str(path))
                self._apply_pred_dir_selection()
                self._sync_class_filter()
            except (ValueError,OSError) as exc:
                status.set(str(exc));return
        for var in self.class_vars.values(): var.set(True)
        self._on_class_filter_changed(render=False)
        self._review_signature=None
        self.render_image()
        self._save_config()
        dialog.destroy()
        self.notify_flow(f"[标签] 已导入{source}"+(f"，检查 {count} 条 YOLO 标注" if count else ""))
