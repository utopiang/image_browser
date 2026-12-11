"""onnxruntime 打包钩子：只收集 CPU 部分，剔除 CUDA/TensorRT 原生库。

环境里装的是 onnxruntime-gpu（与其他项目如 X-AnyLabeling 共用）。
应用代码（model_inference.py）固定使用 CPUExecutionProvider，GPU provider
的数百 MB DLL 运行时永远不会被加载，打包时直接排除以减小体积。

注意：本目录的钩子会覆盖 PyInstaller（hooks-contrib）内置的同名钩子。
"""
from PyInstaller.utils.hooks import collect_dynamic_libs

binaries = [
    (src, dest)
    for (src, dest) in collect_dynamic_libs("onnxruntime")
    if "cuda" not in src.lower() and "tensorrt" not in src.lower()
]
