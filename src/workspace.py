"""图片工作台的布局和交互；文件读写、标签编辑仍由应用负责。"""
from pathlib import Path
import tkinter as tk
from tkinter import font, ttk, messagebox


class WorkspaceMixin:
    IMAGE_SECTIONS = {"browse", "labels", "marks"}
    LIBRARY_PAGE_SIZE = 200
    IMAGE_SCOPES = ("当前图片", "筛选结果", "全部图片")

    def _navigation_indices(self):
        if self._current_module in self.IMAGE_SECTIONS and self._image_search_var.get().strip():
            return self._library_indices
        return range(len(self.image_paths))

    def _scope_paths(self, scope, eligible=None):
        if self._library_filter_after is not None:
            self._apply_library_filter()
        if scope == "当前图片":
            paths = self.image_paths[self.current_index:self.current_index + 1] if self.current_index >= 0 else ()
        elif scope == "筛选结果":
            paths = (self.image_paths[index] for index in self._navigation_indices())
        else:
            paths = self._all_image_paths or self.image_paths
        allowed = set(eligible) if eligible is not None else None
        return tuple(path for path in dict.fromkeys(paths) if allowed is None or path in allowed)

    def _scope_choices(self, eligible=None):
        options = {}
        for scope in self.IMAGE_SCOPES:
            paths = self._scope_paths(scope, eligible)
            options[f"{scope}（{len(paths)} 张）"] = paths
        return options

    def _choose_image_scope(self, title, eligible=None, detail="", action_label="继续", prefer_current=False):
        if getattr(self, "_scan_active", False):
            self.notify_flow(f"[{title}] 请等待图片目录扫描完成")
            return ()
        choices = self._scope_choices(eligible)
        if not any(choices.values()):
            self.notify_flow(f"[{title}] 当前没有可处理的图片")
            return ()
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        body = ttk.Frame(dialog, padding=16)
        body.pack(fill="both", expand=True)
        if detail:
            ttk.Label(body, text=detail, wraplength=440, justify="left").pack(fill="x", pady=(0, 10))
        preferred = 1 if self._image_search_var.get().strip() or self._scope_paths("筛选结果") != self._scope_paths("全部图片") else 2
        selection = tk.StringVar(value=list(choices)[0 if prefer_current else preferred])
        for label, paths in choices.items():
            button = ttk.Radiobutton(body, text=label, variable=selection, value=label)
            button.pack(anchor="w")
            if not paths:
                button.state(["disabled"])
        result = []
        def accept():
            paths = choices[selection.get()]
            if paths:
                result.extend(paths)
                dialog.destroy()
        actions = ttk.Frame(body)
        actions.pack(fill="x", pady=(12, 0))
        ttk.Button(actions, text="取消", command=dialog.destroy).pack(side="right")
        accept_button = ttk.Button(actions, text=action_label, command=accept, style="Action.TButton")
        accept_button.pack(side="right", padx=6)
        def update_accept(*_args):
            accept_button.state(["!disabled" if choices[selection.get()] else "disabled"])
        selection.trace_add("write", update_accept)
        update_accept()
        dialog.bind("<Escape>", lambda _event: dialog.destroy())
        dialog.grab_set()
        dialog.wait_window()
        return tuple(result)

    def _show_task_failures(self, title, failures):
        if not failures:
            return
        dialog = tk.Toplevel(self.root)
        dialog.title(title)
        dialog.transient(self.root)
        dialog.geometry("700x360")
        body = ttk.Frame(dialog, padding=10)
        body.pack(fill="both", expand=True)
        report = tk.Text(body, wrap="word")
        scroll = ttk.Scrollbar(body, command=report.yview)
        report.configure(yscrollcommand=scroll.set)
        scroll.pack(side="right", fill="y")
        report.pack(fill="both", expand=True)
        report.insert("1.0", "\n\n".join(f"{path}\n{error}" for path, error in failures))
        report.configure(state="disabled")
        dialog.bind("<Escape>", lambda _event: dialog.destroy())

    def _navigate_to(self, index, *, fast=False, review=False):
        if not review:
            self._review_queue = None
        if not 0 <= index < len(self.image_paths):
            return False
        if index == self.current_index:
            self._update_image_info()
            return True
        path = self.image_paths[index]
        def retry_navigation():
            target = self._library_path_indices.get(path)
            if target is not None:
                self._navigate_to(target, fast=fast, review=review)
        if not self._resolve_pending_edits(on_resolved=retry_navigation):
            self._render_library_page(follow_current=True)
            self._update_image_info()
            return False
        self._cancel_pending_load()
        self.current_index = index
        if fast:
            self._enter_fast_render_mode()
        if self._current_module == "dedupe":
            self._focus_dedupe_image(self.image_paths[index])
        else:
            self.show_current_image()
        return True

    def _build_library_panel(self, parent):
        """构建图片库区（搜索 + 列表 + 分页 + 最近目录），挂到传入的父容器。

        打开目录的唯一主入口在顶部工具栏（菜单 / Ctrl+O / 空状态引导同路径），
        此处只保留「最近打开」快捷下拉，不再重复放置打开按钮与含子目录开关。
        """
        self._library_pane = ttk.Frame(parent, padding=(8, 8))
        pane = self._library_pane
        heading = ttk.Frame(pane)
        heading.pack(fill="x", pady=(0, 4))
        ttk.Label(heading, text="图片库", style="Title.TLabel").pack(side="left")
        self._library_count_var = tk.StringVar()
        ttk.Label(heading, textvariable=self._library_count_var, style="Hint.TLabel").pack(side="right")
        self._dir_combo = ttk.Combobox(pane, textvariable=self.dir_var, values=self._dir_history, width=30)
        self._dir_combo.pack(fill="x", pady=(0, 6))
        self._dir_combo.bind("<Return>", lambda _e: self.load_image_dir(self.dir_var.get()))
        self._dir_combo.bind("<<ComboboxSelected>>", lambda _e: self.load_image_dir(self.dir_var.get()))
        self._image_search_var = tk.StringVar()
        row = ttk.Frame(pane)
        row.pack(fill="x", pady=(0, 6))
        ttk.Label(row, text="搜索", style="Hint.TLabel").pack(side="left", padx=(0, 5))
        self._image_search_entry = ttk.Entry(row, textvariable=self._image_search_var)
        self._image_search_entry.pack(side="left", fill="x", expand=True)
        self._clear_search_button = self._icon_button(row, "close", lambda: self._image_search_var.set(""), "清空搜索")
        self._image_search_var.trace_add("write", self._schedule_library_filter)
        self._image_search_entry.bind("<Escape>", lambda _e: self._image_search_var.set(""))
        self._image_search_entry.bind("<Return>", self._open_first_search_result)
        listing = ttk.Frame(pane)
        listing.pack(fill="both", expand=True)
        self._library_tree = ttk.Treeview(listing, columns=("name",), show="headings", selectmode="browse", height=7)
        self._library_tree.heading("name", text="图片名称")
        self._library_tree.tag_configure("marked", foreground="#b91c1c", background="#fee2e2")
        self._library_tree.column("name", width=180, minwidth=120, stretch=False)
        self._library_font = font.nametofont("TkDefaultFont", root=self.root)
        scroll = ttk.Scrollbar(listing, orient="vertical", command=self._library_tree.yview)
        horizontal = ttk.Scrollbar(listing, orient="horizontal", command=self._library_tree.xview)
        listing.columnconfigure(0, weight=1)
        listing.rowconfigure(0, weight=1)
        scroll.grid(row=0, column=1, sticky="ns")
        def update_horizontal(first, last):
            horizontal.set(first, last)
            if float(first) == 0 and float(last) == 1:
                horizontal.grid_remove()
            elif not horizontal.winfo_manager():
                horizontal.grid(row=1, column=0, sticky="ew")
        self._library_tree.configure(yscrollcommand=scroll.set, xscrollcommand=update_horizontal)
        self._library_tree.grid(row=0, column=0, sticky="nsew")
        self._library_tree.bind("<Configure>", lambda _e: self._resize_library_column())
        self._library_tree.bind("<<TreeviewSelect>>", self._on_library_select)
        self._library_tree.bind("<Return>", lambda _e: self.canvas.focus_set())
        paging = ttk.Frame(pane)
        self._library_paging = paging
        self._library_prev = self._icon_button(paging, "previous", lambda: self._turn_library_page(-1), "上一页")
        self._library_prev.pack(side="left")
        self._library_page_var = tk.StringVar(value="0 / 0")
        ttk.Label(paging, textvariable=self._library_page_var, anchor="center").pack(side="left", fill="x", expand=True)
        self._library_next = self._icon_button(paging, "next", lambda: self._turn_library_page(1), "下一页")
        self._library_next.pack(side="right")
        self._library_indices = []
        self._library_positions = {}
        self._library_path_indices = {}
        self._library_signature = None
        self._library_page = 0
        self._library_filter_after = None
        self._library_rendered_page = None
        self._library_name_width = 0

    def _build_empty_state(self):
        background = self.canvas.cget("background")
        self._empty_state = tk.Frame(self.image_canvas_host, bg=background)
        tk.Label(self._empty_state, text="图片工作台", bg=background, fg="#ffffff",
                 font=("Microsoft YaHei UI", 16, "bold")).pack()
        tk.Label(self._empty_state, text="打开文件夹，开始浏览和标注", bg=background,
                 fg="#bbc6d6").pack(pady=(4, 18))
        self._icon_button(self._empty_state, "folder", self.open_image_dir, "打开文件夹 · Ctrl+O",
                          text="打开文件夹", color="#ffffff", style="Action.TButton").pack()
        if self.config.get("last_dir"):
            folder = Path(self.config["last_dir"])
            name = folder.name or str(folder)
            if len(name) > 22:
                name = name[:10] + "…" + name[-10:]
            tk.Button(self._empty_state, text=f"继续浏览  ·  {name}", command=self._resume_workspace,
                      relief="flat", borderwidth=0, bg=background, activebackground=background,
                      fg="#8ec5ff", activeforeground="white", cursor="hand2").pack(pady=(8, 0))
        self._empty_state.place(relx=.5, rely=.5, anchor="center")

    def _refresh_workspace(self, rebuild=False):
        if not hasattr(self, "_library_tree"):
            return
        root = self.dir_var.get()
        signature = (id(self.image_paths), len(self.image_paths), root)
        paths_changed = signature != self._library_signature
        if paths_changed:
            self._library_signature = signature
            self._library_names = []
            self._library_path_indices = {path: index for index, path in enumerate(self.image_paths)}
            for path in self.image_paths:
                try:
                    name = str(Path(path).relative_to(root)) if root else Path(path).name
                except ValueError:
                    name = Path(path).name
                self._library_names.append(name)
        if rebuild or paths_changed:
            query = self._image_search_var.get().strip().casefold()
            self._library_indices = [i for i, name in enumerate(self._library_names) if query in name.casefold()]
            self._library_positions = {idx: pos for pos, idx in enumerate(self._library_indices)}
            pos = self._library_positions.get(self.current_index, 0)
            self._library_page = pos // self.LIBRARY_PAGE_SIZE
            self._library_rendered_page = None
        self._render_library_page()
        has_images = 0 <= self.current_index < len(self.image_paths)
        self._empty_state.place_forget() if has_images else self._empty_state.place(relx=.5, rely=.5, anchor="center")
        if not has_images:
            self._index_entry.delete(0, "end")
            self._index_entry.insert(0, "0")
            self._total_label.configure(text=" / 0")
        self._update_dedupe_task_buttons()

    def _refresh_marked_rows(self):
        if not hasattr(self, "_library_tree") or not hasattr(self, "category_text"):
            return
        rows = self._library_tree.get_children()
        paths = {row: self.image_paths[int(row)] for row in rows if int(row) < len(self.image_paths)}
        marked = set()
        categories = self._categories()
        for folder in {Path(path).parent for path in paths.values()}:
            for category in categories:
                try:
                    lines = (folder / f"{category}.txt").read_text(encoding="utf-8-sig").splitlines()
                    marked.update(line.strip() for line in lines)
                except (OSError, UnicodeError):
                    continue
        for row, path in paths.items():
            self._library_tree.item(row, tags=("marked",) if str(path) in marked else ())

    def _render_library_page(self, follow_current=False):
        if follow_current and self.current_index in self._library_positions:
            self._library_page = self._library_positions[self.current_index] // self.LIBRARY_PAGE_SIZE
        count = len(self._library_indices)
        pages = (count + self.LIBRARY_PAGE_SIZE - 1) // self.LIBRARY_PAGE_SIZE
        self._library_page = max(0, min(self._library_page, pages - 1))
        start = self._library_page * self.LIBRARY_PAGE_SIZE
        if self._library_rendered_page != self._library_page:
            self._library_tree.delete(*self._library_tree.get_children())
            visible = self._library_indices[start:start + self.LIBRARY_PAGE_SIZE]
            for idx in visible:
                self._library_tree.insert("", "end", iid=str(idx), values=(self._library_names[idx],))
            self._refresh_marked_rows()
            self._library_name_width = max((self._library_font.measure(self._library_names[idx]) for idx in visible), default=0)
            self._resize_library_column()
            self._library_tree.xview_moveto(0)
            self._library_rendered_page = self._library_page
        searching = bool(self._image_search_var.get().strip())
        self._library_count_var.set(f"{count} / {len(self.image_paths)} 张" if searching else f"{count} 张")
        if pages > 1:
            self._library_paging.pack(fill="x", pady=(4, 0))
        else:
            self._library_paging.pack_forget()
        self._library_page_var.set(f"{self._library_page + 1 if pages else 0} / {pages}")
        self._library_prev.state(["!disabled"] if self._library_page > 0 else ["disabled"])
        self._library_next.state(["!disabled"] if self._library_page + 1 < pages else ["disabled"])
        self._library_tree.heading("name", text="没有匹配图片，请修改搜索词" if not count and self._image_search_var.get().strip() else "图片名称")
        iid = str(self.current_index)
        if self._library_tree.exists(iid):
            if self._library_tree.selection() != (iid,):
                self._library_tree.selection_set(iid)
                self._library_tree.focus(iid)
                self._library_tree.see(iid)

    def _resize_library_column(self):
        width = max(120, self._library_name_width + 20, self._library_tree.winfo_width() - 4)
        if self._library_tree.column("name", "width") != width:
            self._library_tree.column("name", width=width)

    def _schedule_library_filter(self, *_args):
        if self._image_search_var.get():
            self._clear_search_button.pack(side="left", padx=(3, 0))
        else:
            self._clear_search_button.pack_forget()
        if self._library_filter_after:
            self.root.after_cancel(self._library_filter_after)
        self._library_filter_after = self.root.after(160, self._apply_library_filter)

    def _apply_library_filter(self):
        if self._library_filter_after:
            self.root.after_cancel(self._library_filter_after)
        self._library_filter_after = None
        self._review_queue = None
        self._refresh_workspace(rebuild=True)
        self._update_image_info()

    def _on_library_select(self, _event=None):
        selection = self._library_tree.selection()
        if not selection:
            return
        idx = int(selection[0])
        if idx != self.current_index and 0 <= idx < len(self.image_paths):
            self._navigate_to(idx)

    def _open_first_search_result(self, _event=None):
        self._apply_library_filter()
        if self._library_indices:
            idx = self._library_indices[0]
            if self._navigate_to(idx):
                self.canvas.focus_set()
        return "break"

    def _turn_library_page(self, delta):
        self._library_page += delta
        self._render_library_page()

    def _focus_image_search(self, _event=None):
        if self._current_module not in self.IMAGE_SECTIONS:
            self.show_panel(self._workspace_section)
        self._image_search_entry.focus_set()
        self._image_search_entry.selection_range(0, "end")
        return "break"

    def _reload_recursive(self):
        if self.dir_var.get():
            self.load_image_dir(self.dir_var.get())

    def _on_edit_mode_changed(self):
        if self.edit_mode_var.get():
            path = self.image_paths[self.current_index] if 0 <= self.current_index < len(self.image_paths) else ""
            if not path:
                self.edit_mode_var.set(False)
                self.notify_flow("[编辑] 请先打开图片文件夹")
            elif self._move_cancel is not None:
                self.edit_mode_var.set(False)
                self.notify_flow("[编辑] 请等待图片转移结束")
            elif self.editor_tool_var.get() == "浏览":
                self.editor_tool_var.set("选择 / 编辑")
        if not self.edit_mode_var.get():
            self.editor_tool_var.set("浏览")
        self._editor_cancel_drawing()
        self.canvas.delete("polygon_preview")
        self._edit_sel = None
        self._focus_shape = None
        editing = self.edit_mode_var.get()
        if editing:
            self.labels_visible.set(True)
            self.show_gt_var.set(True)
        self._editor_update_hint()
        if editing:
            self.show_panel("labels")
        self.render_image()

    def _toggle_log_command(self):
        self._log_expanded.set(not self._log_expanded.get())
        self._toggle_log()

    def _toggle_log(self):
        if self._log_expanded.get():
            self._log_frame.pack(fill="x")
        else:
            self._log_frame.pack_forget()
        self._log_toggle_btn.configure(text="收起日志" if self._log_expanded.get() else "展开日志")

    def _navigation_target(self, delta):
        if self._current_module in self.IMAGE_SECTIONS and self._image_search_var.get().strip():
            positions = self._library_positions
            if self.current_index not in positions:
                return self._library_indices[0 if delta > 0 else -1] if self._library_indices else None
            pos = positions[self.current_index] + delta
            return self._library_indices[pos] if 0 <= pos < len(self._library_indices) else None
        idx = self.current_index + delta
        return idx if 0 <= idx < len(self.image_paths) else None

    def _update_overview(self, path="", width=0, height=0, size=0):
        self._image_details_var.set(f"{width} × {height} px  ·  {size / 1024:.1f} KB" if path else "尚未选择图片")
        self._img_info_text.configure(state="normal")
        self._img_info_text.delete("1.0", "end")
        self._img_info_text.insert("1.0", path)
        self._img_info_text.configure(state="disabled")

    def _resolve_pending_edits(self, on_resolved=None):
        """切图、换目录、关闭前处理修改（自动保存常开，直接保存）；保存失败时留在当前图片。"""
        if not self._edit_dirty:
            return True
        self._save_current_labels(force=True)
        if self._edit_dirty:
            self._save_blocked_action = on_resolved
            self._save_failure_actions.pack(side="right")
        else:
            self._save_failure_actions.pack_forget()
        return not self._edit_dirty

    def _retry_pending_edits(self):
        action = self._save_blocked_action
        if self._resolve_pending_edits(on_resolved=action):
            self._save_blocked_action = None
            if action:
                action()

    def _discard_pending_edits(self):
        if not self._edit_dirty or not messagebox.askyesno(
                "放弃本次修改", "恢复当前图片的已保存标注？", parent=self.root):
            return
        try:
            self._draft_store.clear(self._edit_path, self._draft_source())
        except OSError as exc:
            self.notify_flow(f"[标签] 无法删除恢复草稿：{exc}")
            return
        self._edit_dirty = False
        self._edit_undo.clear()
        self._edit_sel = self._focus_shape = None
        self._save_failure_actions.pack_forget()
        self._last_draft_signature = None
        self.refresh_current_labels()
        action = self._save_blocked_action
        self._save_blocked_action = None
        if action:
            action()
