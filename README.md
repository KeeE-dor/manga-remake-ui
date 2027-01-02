# Manga Remake · Windows x64

从项目根目录运行 uv，使用 Python 3.12.16。首次安装选择一条命令。启动脚本直接读取 src，无需安装项目本身。

## NVIDIA CUDA 13.0

~~~powershell
uv sync --locked --no-install-project --extra desktop --extra inference-cu130 --extra dev
~~~

## CPU

~~~powershell
uv sync --locked --no-install-project --extra desktop --extra inference --extra dev
~~~

两个推理选项互斥。切换会替换当前环境中的 Torch 和 ONNX Runtime。临时使用 CPU 可在 GPU 版设置中关闭 GPU 加速。每个工作区独立创建环境。

## 启动与自检

将模型放入 models，双击“启动新版.bat”。日常启动无需同步依赖。命令行从仓库根目录执行。

~~~powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m manga_remake doctor --models models
.\.venv\Scripts\python.exe -m manga_remake gui --models models
~~~

依赖变更后运行 uv lock 并审查 uv.lock。PyTorch 使用官方 CPU 或 cu130 索引，ONNX Runtime 使用清华 PyPI 镜像。独立发行版由 packaging 目录中的构建脚本管理。
