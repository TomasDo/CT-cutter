# CT-cut

面向售后人员的 Windows x64 离线工具。按检查查看 CT 序列，按起止层裁剪，可进行 512×512 层内降采样和厚层重建。

## 使用流程

1. 双击 `CT-cut.exe`，打开包含 DICOM 的文件夹。ZIP 需先解压。工具递归扫描子目录，支持无扩展名的 DICOM 文件。
2. 在左侧选择一组序列。预览区支持滚轮和滑块浏览。直接输入起止层，或用“当前层为起点”和“当前层为终点”取值。起止层均包含在结果里。
3. 默认保留原分辨率。尺寸达到 512×512 的方形序列可勾选“层内降采样”。需要减少层数时，勾选“厚层重建”，选择目标层厚并查看预计层数。长方形序列可按原尺寸裁剪和重建厚层。
4. 点击“导出 DICOM…”并选择目标位置。工具新建 `CT-cut-…` 目录，每层保存一个 `.dcm`。可将该目录导入通用 DICOM 查看器。

## DICOM 兼容性

| 输入 | 处理方式 |
| --- | --- |
| 常规单帧灰度 CT | 支持 16 位以及部分厂商的 8 位灰度图像。8 位图像以 16 位 DICOM 输出，保留解码后的像素数值。 |
| Enhanced CT、Legacy Converted Enhanced CT | 按患者空间排序，按明确的时相、堆栈和其他维度索引分组。每层导出为单帧增强型 DICOM，保留该帧的空间信息、像素值转换、窗位和源帧引用。 |
| 压缩的 DICOM | 内置 JPEG Lossless（含 SV1）、JPEG-LS、JPEG 2000、RLE、JPEG Baseline、JPEG Extended、HTJ2K 及 Deflate。已有 JPEG 系列解码失败时可尝试另一套内置解码器。 |
| 缺少 DICOM 文件前导或文件元信息 | 有传输语法时按声明解码。缺少传输语法时，能明确识别字节序且像素长度与图像布局吻合的未压缩 CT 可以读取。 |

体积裁剪要求灰度 CT 具备可用的患者空间信息。定位像和空间信息不足的 CT 会显示具体原因。含补充色表的增强型 CT 以灰度预览，原尺寸导出保留该色表。带额外像素值映射或补充色表的切片保留原尺寸。[DICOM 增强型 CT 图像定义](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_A.38.html)

序列详情显示传输编码。若某层预览失败，界面显示层号和原因。导出范围内若有无法解码的层，工具会清理本次导出的临时文件。压缩输入以未压缩 DICOM 导出，保留已有的有损压缩记录。只裁剪时保留解码后的像素值和空间位置。导出会保留原检查和患者信息，记录源实例引用，并生成独立的序列和实例 UID。操作在本机完成。

## 厚层重建

预设层厚为 0.3、0.5、0.6、0.8、1.0、1.2、1.5、2.0 mm。下拉列表只显示严格大于当前导入序列原层厚、且能在所选范围减少层数的档位。原层厚不一致时，以该序列有效记录中的最大值为准。

工具根据切片中心的患者坐标计算原层间距，沿切片法线对相邻薄层的 HU 加权平均，并保留每张厚层使用的源图像或源帧引用。

范围边界按首末源切片中心各延伸半个原层间距计算。目标层厚无法整除覆盖范围时，相邻输出厚层会重叠，层间距相应缩小。界面显示预计层数、覆盖长度和输出层间距。导出分别记录名义层厚、实际层间距及新切片中心坐标。[DICOM 图像平面定义](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)

厚层输出是从现有 DICOM 重采样生成的派生图像。厚层重建要求切片等间距、层内网格对齐、原始层厚有效且具有线性 HU 标定。输入几何或像素值不适用时，界面会显示原因。

## 开发和打包

在装有 Python 3.12 的开发环境中安装依赖，然后启动 `main.py`。自动测试使用本地生成的合成 DICOM。

```powershell
py -3.12-64 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-dev.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe main.py
```

版本号定义在 `ctcut/__init__.py` 的 `__version__`。软件标题栏显示该版本，Windows 打包脚本用它设置可执行文件的版本信息和压缩包文件名。

在 Windows x64 上运行 `powershell -ExecutionPolicy Bypass -File .\build-windows.ps1`，当前版本生成 `dist/CT-cut-0.1.0-windows-x64.zip`。脚本在生成压缩包前核对可执行文件版本并检查内置解码器能否加载。使用者解压整包后运行其中的 `CT-cut/CT-cut.exe`，无需单独安装 Python 或解码器。 [PyInstaller 手册](https://www.pyinstaller.org/en/stable/usage.html#capturing-windows-version-data)

打包引入 `pylibjpeg-libjpeg` 和 `pylibjpeg-openjpeg`，两者分别采用 GPLv3 和 MIT 许可证。[libjpeg 插件许可证](https://github.com/pydicom/pylibjpeg-libjpeg/blob/main/LICENSE) · [OpenJPEG 插件许可证](https://github.com/pydicom/pylibjpeg-openjpeg/blob/main/LICENSE)

## 几何验证

降采样按原像素面积加权，每层保持物理视野、方向和沿切片法线的位置，同时更新像素间距及首像素中心坐标。行列间距和坐标定义见 [DICOM 图像平面模块](https://dicom.nema.org/medical/dicom/current/output/chtml/part03/sect_C.7.6.2.html)。

## 当前验收

- 在 macOS 上用合成数据走通桌面界面的目录扫描、预览、取起止层和后台导出。自动测试覆盖切片排序、空间坐标、像素值、取消及写入失败后的清理。
- 用现有 512×512 和 768×768 样本各导出 11 层，核对了视野、输出尺寸和源文件哈希。用 Weasis 4.7.3 打开合成原序列和导出序列，核对了轴向方向、12 层与 6 层的数量，以及约 120 mm 的标尺读数。
- 在 macOS 上用两套 JPEG Lossless SV1 现场样本验证了桌面预览。选中序列分别有 2250 层和 2081 层，各裁剪 11 层按原分辨率导出，与独立解码器的像素值逐点一致。两组完整降采样后分别导出 2250 张和 2081 张 512×512 DICOM，核对了输出层数、源实例引用以及抽样层的方向、位置和物理视野。两份源 ZIP 各自的 SHA-256 在测试前后一致。
- 在 macOS 上通过 Qt 界面验证 4 组现场 MPR 序列，涵盖 566×844 和 1966×768，共 265 层。完整导出后逐层比对像素、位置、方向和间距。再次从两套 JPEG Lossless SV1 现场数据中各抽测 5 层预览、3 层原尺寸裁剪和 3 层降采样。
- 用合成样本覆盖新增传输编码、增强型 CT 的多时相分组、逐帧参数和源帧引用。公开 Enhanced CT 样本的两帧导出后，像素与补充色表逐项一致，导出文件通过 DICOM IOD 结构检查。[公开测试样本](https://github.com/pydicom/pydicom-data/blob/master/data_store/data/eCT_Supplemental.dcm)
- macOS arm64 的 PyInstaller 测试包通过解码器加载检查并启动了 Qt 界面。
- 厚层重建通过合成数据的 HU、填充值、患者空间坐标、多帧引用和取消回归测试。增强型厚层输出通过 DICOM IOD 结构检查。经 macOS Qt 界面将一组 JPEG Lossless SV1 现场 CT 从 2,250 层导出为 743 张 1 mm 厚层，也将两组长方形 MPR 从 72、62 层导出为 36、31 张 10 mm 厚层。回读核对了所有输出层的几何和抽样层的 HU。
- 待在 Windows x64 上生成压缩包，并在未安装 Python 的 Windows x64 环境中启动程序，重复导入、预览、裁剪、导出及查看器验证。
