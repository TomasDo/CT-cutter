# CT-cut

面向售后人员的 Windows x64 离线工具。按检查查看 CT 序列，按起止层裁剪，并可将每层降采样到 512×512。

## 使用流程

1. 双击 `CT-cut.exe`，打开包含 DICOM 的文件夹。工具会扫描子目录，也能识别带有 DICOM 文件头且没有扩展名的文件。
2. 在左侧选择一组序列。预览区支持滚轮和滑块浏览。直接输入起止层，或用“当前层为起点”和“当前层为终点”取值。起止层均包含在结果里。
3. 默认保留原分辨率。勾选“降采样”后，输出尺寸为 512×512。已是 512×512 的图像保留原像素和空间位置，小于 512×512 的方形图像可按原分辨率导出。
4. 点击“导出 DICOM…”并选择目标位置。工具新建 `CT-cut-…` 目录，每层保存一个 `.dcm`。可将该目录导入通用 DICOM 查看器。

支持常规单帧、未压缩、16 位灰度的方形 CT。无法处理的序列会在选择后显示原因。导出会保留原检查和患者信息、记录源实例引用，并为结果生成独立的序列和实例 UID。操作均在本机完成，源文件只读。

## 开发和打包

在装有 Python 3.12 的开发环境中安装依赖，然后启动 `main.py`。测试仅使用本地生成的合成 DICOM。

```powershell
py -3.12-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py
```

在 Windows x64 上运行 `powershell -ExecutionPolicy Bypass -File .\build-windows.ps1`，生成 `dist/CT-cut-windows-x64.zip`。使用者解压整包后运行其中的 `CT-cut/CT-cut.exe`，无需单独安装 Python。打包依赖见 [PyInstaller 手册](https://www.pyinstaller.org/en/latest/index.html)。

## 几何验证

降采样按原像素面积加权，每层保持物理视野、方向和沿切片法线的位置，同时更新像素间距及首像素中心坐标。行列间距和坐标定义见 [DICOM 图像平面模块](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)。

## 当前验收

- 在 macOS 上用合成数据走通桌面界面的目录扫描、预览、取起止层和后台导出。自动测试覆盖切片排序、空间坐标、像素值、取消及写入失败后的清理。
- 用现有 512×512 和 768×768 样本各导出 11 层，核对了视野、输出尺寸和源文件哈希。用 Weasis 4.7.3 打开合成原序列和导出序列，核对了轴向方向、12 层与 6 层的数量，以及约 120 mm 的标尺读数。
- 待在 Windows x64 上运行打包脚本，并在未安装 Python 的 Windows x64 环境中启动解压后的程序，重复导入、预览、裁剪、导出及查看器验证。
