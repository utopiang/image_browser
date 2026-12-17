# 图片筛选工具 (Image Browser)

一款基于 Tkinter 的轻量级图片浏览与数据集筛选工具：图片预览与标注编辑（YOLO / LabelMe / COCO）、分类标记与批量转移、视频抽帧（decord 引擎）、相似图片去重（纯 CPU：pHash + 颜色直方图）。无 GPU/CUDA 依赖。

> 当前版本：**v1.1.2** ｜ 详细变更见 [VERSION_LOG.md](VERSION_LOG.md)

## 功能特性

- **数据浏览**：jpg / png / bmp / webp 预览；滚轮缩放、拖拽平移；A / D 或方向键切图；序号跳转；关闭后自动恢复上次浏览位置；可选递归子目录。
- **标注编辑**：水平框 HBB、旋转框 OBB、多边形分割的新建、移动、缩放、旋转、删改顶点；对象列表与画布联动，右键改类别 / 删除；自动保存常开（Ctrl+S 手动兜底）。
- **格式与转换**：自动发现 YOLO / LabelMe 标注；支持 YOLO（HBB / OBB / 分割）、LabelMe JSON、COCO JSON（含 RLE mask）相互转换，输出转换报告。
- **分类整理**：多分类一键标记，标记文件存图片目录（如「合格.txt」）；批量转移时自动同步同名标签文件。
- **视频抽帧**：按秒 / 帧间隔批量抽帧；灰图与相似帧过滤；每个视频独立进度与失败重试。
- **相似去重**：pHash 距离阈值 + 颜色相似度阈值可调，自动分组；每组勾选保留项后批量转移。

快捷键：V / E 浏览 / 编辑，R / O / P 绘制 HBB / OBB / 多边形，A / D 切图，F 适应窗口，T 显隐全部标注，Tab 显隐预测 PRED，Delete 删除，Ctrl+Z 撤销，Ctrl+S 保存，Ctrl+O 打开目录。

## 安装与运行

### 方法一：远程安装（源码运行，适合自行更新的用户）

**Windows**：
1. 安装 Python 3.10+（勾选 *Add Python to PATH*）
2. `git clone -b tkinter https://github.com/utopiang/image_browser.git && cd image_browser`
3. `pip install -r requirements.txt`
4. `python main.py`

**Linux**：
1. `git clone -b tkinter https://github.com/utopiang/image_browser.git && cd image_browser`
2. `sudo apt install python3-venv python3-tk libgl1 libglib2.0-0`
3. `python3 -m venv venv && source venv/bin/activate && pip install -r requirements.txt`
4. `python main.py`（需图形环境 X11 / Wayland）

### 方法二：安装包安装（打包产物，免 Python，适合分发）

**Windows**：下载已发布的 Windows 安装包，或按下文打包生成 `ImageBrowser_v1.1.0_cpu_win.exe`，双击运行；配置与日志在 `C:\Users\<用户>\.image_browser`。

**Linux**：获取打包产物（`ImageBrowser_*_linux` 目录或其 `tgz` 压缩包均可）。目录形式直接运行：

```bash
./ImageBrowser_*_linux/run_ImageBrowser_*_linux.sh
```

tgz 压缩包先解压再运行同上；首次运行缺系统库时补装：`sudo apt install libgl1 libglib2.0-0`。

## 模型推理

打开图片目录时自动识别同目录的同名 LabelMe JSON，手动编辑直接保存到图片旁。其他标签目录、YOLO TXT 和 COCO 仍可手动导入。

在「标签检查 → 模型推理」加载本地 YAML。单图和批量推理均写入图片旁的同名 LabelMe JSON，例如 `train/a.jpg` 对应 `train/a.json`。默认追加，保留原标注，跳过类别、形状和坐标相同的重复框。勾选「标签覆盖」并确认后，直接用本次预测替换全部标注，不生成备份，空结果会清空标注。人工和预测仍可分层显示。遇到同名不同扩展名的图片，第二张使用带扩展名的文件名，如 `a.png.json`。兼容读取旧版 `.predictions` 目录。

在同一面板点击「导出预测 TXT…」，选择输出位置。程序从当前图片列表导出已有模型结果，在选定目录的 `.predictions` 下新建一个导出目录。`labels/` 保留图片相对目录，`classes.txt` 记录类别 ID 顺序。TXT 按预测形状写出 YOLO 水平框或多边形，并保留置信度。同目录中有同名的不同格式图片时，后导出的 TXT 文件名会带上原图片扩展名。

把以下配置保存为 `model.yaml`，与模型放在一起。支持 YOLOv8 / YOLO26 的 FP32 ONNX 目标检测和实例分割。程序根据张量形状和 ONNX 元数据识别任务。类别按模型 ID 排列，已有人工标签时须与人工类别表同名。

```yaml
schema_version: 1
name: 零件检测器
type: yolov8
model_path: ./model.onnx
conf_threshold: 0.25
iou_threshold: 0.45
classes: [零件, 缺陷]
# roi: [0.1, 0.1, 0.8, 0.8]
```

固定输入尺寸直接从 ONNX 读取。动态输入尺寸可从模型的 `imgsz` 元数据读取，也可在 YAML 中指定 `input_size: [宽度, 高度]`。置信度从 YAML 读取，`iou_threshold` 用于原始候选框的 NMS。模型已输出最终框时，程序按置信度筛选。

勾选「仅推理 ROI 区域」后，可输入左上和右下两组归一化坐标。X 从左向右增加，Y 从上向下增加，左上 `0, 0` 和右下 `1, 1` 覆盖全图。YAML 可选填 `roi: [左上X, 左上Y, 右下X, 右下Y]`。加载旧版 YAML 时，若左上 Y 大于右下 Y，程序自动将两个 Y 转换为 1−Y。裁剪区等比缩放并补边，检测框或分割多边形映射回整张原图后保存。

源码运行时，用 `python -m pip install -r requirements.txt` 安装 CPU ONNX Runtime 和 PyYAML。发行包包含这两项依赖，模型和 YAML 按需准备。

如果 Windows 的 `env` 已安装 `onnxruntime-gpu`，源码推理可以直接使用它的 CPU 执行提供程序。打包时可在 PowerShell 临时指定 CPU 版模块路径，保留 `env` 中原有的 GPU 依赖。

```powershell
conda activate env
python -m pip install --target "$env:TEMP/image-browser-ort-cpu" --no-deps onnxruntime
$env:PYTHONPATH = "$env:TEMP/image-browser-ort-cpu"
python build.py
```

## 打包发布（Windows / Linux）

> PyInstaller 不支持交叉编译：Windows 包在 Windows 打包，Linux 包在 Linux 打包（或用离线构建包在 Windows 备好、拷到 Linux 构建）。

### Windows（Python 3.10）

```bash
pip install -r requirements.txt pyinstaller
python build.py             # onefile + 窗口模式（默认）
python build.py --onedir    # 目录形态，启动更快
```

产物：`dist/ImageBrowser_v1.1.0_cpu_win.exe`（单文件）或同名目录（onedir），目标机免装 Python。

### Linux（x86_64 + Python 3.10）

**方式 A：离线构建包（推荐）** —— 使用 Windows 侧备好的 `dist/linux_build_kit_v1.1.0.zip`（含全部依赖 wheel、锁版清单、源码与脚本）：

```bash
unzip linux_build_kit_v1.1.0.zip && cd linux_build_kit
chmod +x build_offline.sh && ./build_offline.sh
```

脚本自动选择：**系统依赖已齐（PyInstaller / numpy / cv2 / decord / Pillow / appdirs）则直接打包，什么都不装**；仅缺依赖时才用本地 wheels/ 离线补装（venv 或 pip --user，均免联网、免 sudo）。环境最简要求：Python 3.10 + pip。

**方式 B：联网直接构建**

```bash
sudo apt install python3-venv python3-tk libgl1 libglib2.0-0
python3 -m venv venv && source venv/bin/activate
pip install pyinstaller Pillow opencv-python-headless decord numpy appdirs
python build.py --onedir
```

### Linux 产物运行与分发

**构建机本机直接运行**（构建完即可验证）：

```bash
./dist/ImageBrowser_*_linux/run_ImageBrowser_*_linux.sh
```

**分发到其他机器**：

```bash
cd dist && tar czf ../ImageBrowser_linux.tgz ImageBrowser_*_linux   # 构建机打包
tar xzf ImageBrowser_linux.tgz && ./ImageBrowser_*_linux/run_ImageBrowser_*_linux.sh   # 目标机
```

目标机免装 Python；GUI 需图形环境，无头服务器无法运行。

## 常见问题

- **打包失败**：`pip show pyinstaller` 确认安装；清理后重试 `rmdir /s /q build dist 2>nul & python build.py`。
- **Linux 启动报 `pkg_resources` / `appdirs` / `packaging` 相关 ImportError**：build.py 已排除 `pkg_resources`（其启动钩子会连带要求 appdirs、packaging 等一系列依赖）。若用旧版 build.py 打的包出现此类错误，换最新 build.py 重新打包即可；若运行期报 `ModuleNotFoundError: pkg_resources`（说明某依赖运行时真的需要它），从排除清单删掉该行重打。
- **glibc 兼容**：在哪版发行版打包，只能运行在 ≥ 该 glibc 的系统；需兼容老系统就在老系统（如 Ubuntu 20.04）打包。
- **撤销**：Ctrl+Z 只撤销标注编辑，不恢复已转移的文件。

## 配置与数据

- 配置：`~/.image_browser/tk_config.json`（浏览进度、分类列表、去重任务、性能模式等）。
- 标记：图片所在目录下以分类命名的 txt（如「合格.txt」），每行一个绝对路径。
- 标注格式要点：YOLO 自动识别标准 `cx cy w h`，`xyxy` / 四点 polygon 需在「来源与格式设置」手动指定；COCO 的 OBB 以四角 segmentation + `shape_type=rotation` 表示；含孔洞的 RLE mask 保持原样（可改类别 / 删除，不转会丢孔洞的 polygon）；导出的 YOLO 含形状辅助信息，训练用请按单一目标任务导出。

## 项目结构

```
image_browser/
├── main.py                    # 程序入口
├── build.py                   # PyInstaller 打包脚本（CPU-only，含 Linux 支持）
├── requirements.txt           # 依赖：Pillow / opencv-python-headless / decord / appdirs
├── src/
│   ├── config.py              # 配置管理
│   ├── tk_app.py              # 主应用、视频抽帧与去重任务
│   ├── workspace.py           # 图片库、搜索与工作台交互
│   ├── annotation_editor.py   # HBB / OBB / polygon 编辑交互
│   ├── annotation_formats.py  # 格式读取、写入与转换
│   ├── annotation_workflow.py # 标签面板与导入导出流程
│   ├── ui_icons.py            # 统一线性图标
│   └── models/                # 图片列表 / 文件操作 / YOLO 标签模型
```

## License

MIT License
