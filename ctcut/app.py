"""Chinese desktop workflow for browsing and exporting CT slices."""

import sys
from html import escape
from collections.abc import Callable
from pathlib import Path
from threading import Event

from PySide6.QtCore import QObject, QRect, QSize, Qt, QSignalBlocker, QThread, QTimer, QUrl, Signal, Slot
from PySide6.QtGui import QColor, QCloseEvent, QDesktopServices, QImage, QPainter, QWheelEvent
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ctcut import __version__
from ctcut.dicom import (
    TARGET_SIZE, Cancelled, DicomError, ScanResult, Series, encoding_name,
    export_series, preview_slice, scan_folder,
)


THICKNESS_PRESETS = (0.3, 0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)


class Job(QThread):
    progress = Signal(int, int)

    def __init__(self, operation: Callable, parent: QObject | None = None):
        super().__init__(parent)
        self.operation = operation
        self.cancelled = Event()
        self.outcome = (None, "", False)

    def check_cancel(self) -> None:
        if self.cancelled.is_set():
            raise Cancelled()

    @Slot()
    def run(self) -> None:
        try:
            result = self.operation(self.check_cancel, self.progress.emit)
        except Cancelled:
            self.outcome = (None, "", True)
        except DicomError as exc:
            self.outcome = (None, str(exc), False)
        except OSError:
            self.outcome = (None, "文件访问失败，请检查文件权限和可用磁盘空间。", False)
        except Exception:
            self.outcome = (None, "处理失败，请检查输入文件。", False)
        else:
            self.outcome = (result, "", False)


class SliceViewer(QWidget):
    stepped = Signal(int)

    def __init__(self):
        super().__init__()
        self.image = QImage()
        self.message = "打开 DICOM 文件夹以开始"
        self.setMinimumSize(300, 260)
        self.setAccessibleName("CT 切片预览")

    def display(self, image: QImage | None, message: str = "", *, column_to_row: float = 1) -> None:
        self.image = image if image is not None else QImage()
        self.message = message
        self.column_to_row = column_to_row
        self.update()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor("#0b1018"))
        if self.image.isNull():
            painter.setPen(QColor("#a9b8cd"))
            painter.drawText(self.rect().adjusted(12, 0, -12, 0),
                             Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, self.message)
            return
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        ratio = self.image.width() / self.image.height() * self.column_to_row
        available = self.size() - QSize(24, 24)
        width = max(1, int(min(available.width(), available.height() * ratio)))
        height = max(1, int(min(available.height(), available.width() / ratio)))
        left = (self.width() - width) // 2
        top = (self.height() - height) // 2
        painter.drawImage(QRect(left, top, width, height), self.image)

    def wheelEvent(self, event: QWheelEvent):
        delta = event.angleDelta().y()
        if self.isEnabled() and delta:
            steps = max(1, abs(delta) // 120)
            self.stepped.emit(-steps if delta > 0 else steps)
            event.accept()
        else:
            super().wheelEvent(event)


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"CT-cut {__version__}")
        self.resize(1180, 800)
        self.setMinimumSize(890, 680)
        self.series: Series | None = None
        self.folder: Path | None = None
        self.output: Path | None = None
        self.thread: Job | None = None
        self.closing = False
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(55)
        self.preview_timer.timeout.connect(self.show_slice)
        self.build_ui()
        self.refresh_controls()

    def build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(18, 14, 18, 14)
        root.setSpacing(12)

        header = QHBoxLayout()
        title = QLabel("CT-cut")
        title.setObjectName("title")
        header.addWidget(title)
        self.location = QLabel("本地 DICOM 序列处理")
        self.location.setObjectName("muted")
        header.addWidget(self.location, 1)
        self.open = QPushButton("打开 DICOM 文件夹…")
        self.open.clicked.connect(self.choose_folder)
        header.addWidget(self.open)
        root.addLayout(header)

        split = QSplitter()
        root.addWidget(split, 1)
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 8, 0)
        left_layout.addWidget(QLabel("CT 序列"))
        self.tree = QTreeWidget()
        self.tree.setMinimumWidth(300)
        self.tree.setHeaderLabels(["序列 / 描述", "尺寸", "层数"])
        self.tree.header().setStretchLastSection(False)
        self.tree.header().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.tree.header().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.header().setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.currentItemChanged.connect(self.select_series)
        left_layout.addWidget(self.tree, 1)
        self.series_detail = QLabel("选择一组序列查看切片")
        self.series_detail.setWordWrap(True)
        self.series_detail.setTextFormat(Qt.TextFormat.PlainText)
        self.series_detail.setObjectName("muted")
        left_layout.addWidget(self.series_detail)
        split.addWidget(left)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.setContentsMargins(8, 0, 0, 0)
        self.slice_label = QLabel("切片预览")
        right_layout.addWidget(self.slice_label)
        self.viewer = SliceViewer()
        self.viewer.stepped.connect(lambda amount: self.slider.setValue(self.slider.value() + amount))
        right_layout.addWidget(self.viewer, 1)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setAccessibleName("当前切片")
        self.slider.setRange(1, 1)
        self.slider.valueChanged.connect(self.slice_changed)
        right_layout.addWidget(self.slider)
        split.addWidget(right)
        split.setStretchFactor(1, 1)
        split.setSizes([380, 740])

        panel = QFrame()
        panel.setObjectName("exportPanel")
        settings = QGridLayout(panel)
        self.first = QSpinBox()
        self.last = QSpinBox()
        self.set_first = QPushButton("当前层为起点")
        self.set_last = QPushButton("当前层为终点")
        for label, spin, button, position in (
            ("起始层", self.first, self.set_first, 0), ("结束层", self.last, self.set_last, 3),
        ):
            caption = QLabel(label)
            caption.setBuddy(spin)
            spin.setRange(1, 1)
            spin.setAccessibleName(label)
            spin.valueChanged.connect(self.refresh_controls)
            button.clicked.connect(lambda checked=False, spin=spin: spin.setValue(self.slider.value()))
            settings.addWidget(caption, 0, position)
            settings.addWidget(spin, 0, position + 1)
            settings.addWidget(button, 0, position + 2)
        self.resize_check = QCheckBox("层内降采样")
        self.resize_check.toggled.connect(self.refresh_controls)
        self.target = QComboBox()
        self.target.setAccessibleName("目标分辨率")
        self.target.addItem("512 × 512")
        self.summary = QLabel()
        self.thick_check = QCheckBox("厚层重建")
        self.thick_check.toggled.connect(self.refresh_controls)
        self.thickness = QComboBox()
        self.thickness.setAccessibleName("目标层厚")
        self.thickness.setPlaceholderText("选择层厚")
        self.thickness.setToolTip("目标层厚（mm）")
        self.thickness.currentIndexChanged.connect(self.refresh_controls)
        self.thickness_detail = QLabel()
        self.thickness_detail.setWordWrap(True)
        self.thickness_detail.setObjectName("muted")
        self.export = QPushButton("导出 DICOM…")
        self.export.setMinimumWidth(148)
        self.export.setObjectName("primary")
        self.export.clicked.connect(self.choose_destination)
        settings.addWidget(self.resize_check, 1, 0, 1, 2)
        settings.addWidget(self.target, 1, 2)
        settings.addWidget(self.summary, 1, 3, 1, 4)
        settings.addWidget(self.thick_check, 2, 0, 1, 2)
        settings.addWidget(self.thickness, 2, 2, 1, 2)
        settings.addWidget(self.thickness_detail, 2, 4, 1, 3)
        settings.addWidget(self.export, 0, 7, 3, 1)
        settings.setColumnStretch(6, 1)
        root.addWidget(panel)

        footer = QHBoxLayout()
        self.status = QLabel("就绪")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setMaximumWidth(180)
        self.progress.hide()
        footer.addWidget(self.progress)
        self.cancel = QPushButton("取消")
        self.cancel.clicked.connect(self.cancel_job)
        self.cancel.hide()
        footer.addWidget(self.cancel)
        self.open_result = QPushButton("打开结果文件夹")
        self.open_result.clicked.connect(self.show_result)
        self.open_result.hide()
        footer.addWidget(self.open_result)
        root.addLayout(footer)

    def choose_folder(self) -> None:
        source = QFileDialog.getExistingDirectory(self, "选择 DICOM 文件夹", str(self.folder or Path.home()))
        if source:
            self.load_folder(Path(source))

    def load_folder(self, folder: Path) -> None:
        self.start_job("正在扫描 DICOM 文件…", lambda check, notify: (
            folder, scan_folder(folder, check, lambda count: notify(count, 0))
        ))

    def populate(self, folder: Path, result: ScanResult) -> None:
        self.folder = folder
        self.location.setText(folder.name or str(folder))
        self.location.setTextFormat(Qt.TextFormat.PlainText)
        self.location.setToolTip(str(folder))
        self.tree.clear()
        studies = {}
        first_enabled = None
        for series in result.series:
            if series.study_uid not in studies:
                raw_date, raw_time = series.study_date, series.study_time
                date = (f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:8]}"
                        if len(raw_date) == 8 else "日期未知")
                time = f" {raw_time[:2]}:{raw_time[2:4]}" if len(raw_time) >= 4 else ""
                study = QTreeWidgetItem(self.tree, [f"检查 {len(studies) + 1} · {date}{time}"])
                study.setFlags(study.flags() & ~Qt.ItemFlag.ItemIsSelectable)
                study.setFirstColumnSpanned(True)
                study.setExpanded(True)
                studies[series.study_uid] = study
            shape = " × ".join(map(str, series.dimensions)) if series.dimensions else "—"
            description = series.description or "未命名序列"
            name = f"{series.number}  {description}" if series.number else description
            item = QTreeWidgetItem(studies[series.study_uid], [name, shape, str(len(series.slices))])
            item.setData(0, Qt.ItemDataRole.UserRole, series)
            encodings = " / ".join(encoding_name(syntax) for syntax in series.encodings)
            item.setToolTip(0, f"<p>{escape(name)}<br>{escape(encodings)}<br>{escape(series.issue)}</p>")
            if not series.issue and first_enabled is None:
                first_enabled = item
        if first_enabled is not None:
            self.tree.setCurrentItem(first_enabled)
        count = len(result.series)
        message = f"扫描完成，发现 {count} 组 CT 序列。" if count else "未找到 CT 序列。"
        if result.unreadable:
            message += f" {result.unreadable} 个文件或目录无法读取。"
        self.status.setText(message)

    def select_series(self, item: QTreeWidgetItem | None, previous=None) -> None:
        self.preview_timer.stop()
        self.series = item.data(0, Qt.ItemDataRole.UserRole) if item else None
        valid = bool(self.series and not self.series.issue)
        total = len(self.series.slices) if valid else 1
        for widget, value in ((self.first, 1), (self.last, total), (self.slider, 1)):
            widget.blockSignals(True)
            widget.setRange(1, total)
            widget.setValue(value)
            widget.blockSignals(False)
        self.resize_check.setChecked(False)
        self.thick_check.setChecked(False)
        with QSignalBlocker(self.thickness):
            self.thickness.setCurrentIndex(-1)
        if self.series:
            description = self.series.description or "未命名序列"
            encodings = " / ".join(encoding_name(syntax) for syntax in self.series.encodings)
            if self.series.slices and self.series.slices[0].enhanced is not None:
                encodings = "增强型 CT · " + encodings
            details = self.series.issue or self.series.resize_issue or "滚轮或滑块可逐层浏览"
            if self.series.supplemental_color and not self.series.issue:
                details = "预览显示灰度，原尺寸导出保留补充色表。" + details
            self.series_detail.setText(f"{description} · {encodings}\n{details}")
        else:
            self.series_detail.setText("选择一组序列查看切片")
        self.slice_changed()
        self.refresh_controls()

    def slice_changed(self, value: int = 1) -> None:
        if self.series and not self.series.issue:
            self.slice_label.setText(f"切片 {self.slider.value()} / {len(self.series.slices)}")
            self.preview_timer.start()
        else:
            self.slice_label.setText("切片预览")
            self.viewer.display(None, self.series.issue if self.series else "请选择可预览的 CT 序列")

    def show_slice(self) -> None:
        if not self.series or self.series.issue:
            return
        layer = self.slider.value()
        try:
            pixels, spacing = preview_slice(self.series.slices[layer - 1])
            image = QImage(pixels.data, pixels.shape[1], pixels.shape[0], pixels.strides[0],
                           QImage.Format.Format_Grayscale8).copy()
        except DicomError as exc:
            self.viewer.display(None, f"第 {layer} 层无法预览。{exc}")
        except (ValueError, TypeError, RuntimeError):
            self.viewer.display(None, f"第 {layer} 层无法预览，请检查切片的窗宽和窗位。")
        else:
            self.viewer.display(image, column_to_row=spacing[1] / spacing[0])

    def refresh_controls(self) -> None:
        idle = self.thread is None
        valid = bool(self.series and not self.series.issue)
        enabled = idle and valid
        self.open.setEnabled(idle)
        self.tree.setEnabled(idle)
        self.viewer.setEnabled(enabled)
        self.open_result.setEnabled(idle)
        for widget in (self.first, self.last, self.slider, self.set_first, self.set_last):
            widget.setEnabled(enabled)
        resize_issue = self.series.resize_issue if valid else ""
        self.resize_check.setEnabled(enabled and not resize_issue)
        self.resize_check.setToolTip(resize_issue)
        self.target.setEnabled(enabled and self.resize_check.isChecked())
        first, last = self.first.value(), self.last.value()
        count = last - first + 1
        thickness_error = ""
        thickened = self.thick_check.isChecked()
        source_range = None
        plans = {}
        if valid and count > 0:
            try:
                source_range = self.series.thickness_range(first, last)
            except DicomError as exc:
                thickness_error = str(exc)
            else:
                for target in THICKNESS_PRESETS:
                    try:
                        plans[target] = source_range.plan(target)
                    except DicomError:
                        continue
                if not plans:
                    if source_range.source_thickness >= THICKNESS_PRESETS[-1]:
                        thickness_error = f"原最大层厚 {source_range.source_thickness:g} mm，暂无更厚的档位。"
                    else:
                        thickness_error = "所选范围没有可用的层厚档位。"
        selected = self.update_thickness_choices(tuple(plans))
        self.thick_check.setEnabled(enabled and (bool(plans) or thickened))
        self.thick_check.setToolTip(thickness_error or "合并相邻切片，生成目标层厚的派生序列。")
        self.thickness.setEnabled(enabled and thickened and bool(plans))
        detail = thickness_error
        if plans:
            detail = (f"原最大层厚 {source_range.source_thickness:.4g} mm · "
                      f"原层间距 {source_range.input_spacing:.4g} mm")
            if thickened:
                if selected is None:
                    thickness_error = detail = "请选择目标层厚。"
                else:
                    plan = plans[selected]
                    count = plan.count
                    gap = f" · 输出层间距 {plan.spacing:.4g} mm" if plan.spacing is not None else " · 单层"
                    detail = f"覆盖 {source_range.coverage:.4g} mm{gap}"
        self.thickness_detail.setText(detail)
        if not valid:
            self.summary.setText("选择可导出的序列")
        elif count < 1:
            self.summary.setText("结束层须大于或等于起始层")
        elif thickened and thickness_error:
            self.summary.setText("调整厚层重建设置后可导出")
        else:
            rows, columns = (TARGET_SIZE, TARGET_SIZE) if self.resize_check.isChecked() else self.series.dimensions
            self.summary.setText(f"预计导出 {count} 层 · {rows} × {columns}")
        self.export.setEnabled(enabled and count > 0 and not (thickened and thickness_error))

    def update_thickness_choices(self, choices: tuple[float, ...]) -> float | None:
        current = self.thickness.currentData()
        if current not in choices:
            current = choices[0] if choices and not self.thick_check.isChecked() else None
        old_choices = tuple(self.thickness.itemData(i) for i in range(self.thickness.count()))
        with QSignalBlocker(self.thickness):
            if choices != old_choices:
                self.thickness.clear()
                for target in choices:
                    self.thickness.addItem(f"{target:.1f} mm", target)
            self.thickness.setCurrentIndex(self.thickness.findData(current) if current is not None else -1)
        return current

    def choose_destination(self) -> None:
        home = QFileDialog.getExistingDirectory(self, "选择结果存放位置", str(self.folder.parent))
        if home:
            self.export_to(Path(home))

    def export_to(self, destination: Path) -> None:
        series = self.series
        first, last = self.first.value(), self.last.value()
        resize = self.resize_check.isChecked()
        thickened = self.thick_check.isChecked()
        thickness = self.thickness.currentData() if thickened else None

        def export_selected(check, notify):
            count = last - first + 1
            if thickened:
                if thickness is None:
                    raise DicomError("请选择目标层厚。")
                count = series.thickness_range(first, last).plan(thickness).count
            return export_series(series, first, last, resize, destination, check, notify,
                                 thickness=thickness), count

        self.start_job("正在导出 DICOM…", export_selected)

    def show_result(self) -> None:
        if self.output and not QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output))):
            QMessageBox.information(self, "结果文件夹", str(self.output))

    def start_job(self, message: str, operation: Callable) -> None:
        self.thread = Job(operation, self)
        self.thread.progress.connect(self.update_progress)
        self.thread.finished.connect(self.finish_job)
        self.thread.finished.connect(self.thread.deleteLater)
        self.status.setText(message)
        self.progress.setRange(0, 0)
        self.progress.show()
        self.cancel.setEnabled(True)
        self.cancel.show()
        self.refresh_controls()
        self.thread.start()

    @Slot(int, int)
    def update_progress(self, done: int, total: int) -> None:
        if total:
            self.progress.setRange(0, total)
            self.progress.setValue(done)
        elif self.thread and not self.thread.cancelled.is_set():
            self.status.setText(f"正在扫描 DICOM 文件，已发现 {done} 组 CT 序列…")

    @Slot()
    def cancel_job(self) -> None:
        if self.thread:
            self.thread.cancelled.set()
            self.cancel.setEnabled(False)
            self.status.setText("正在取消…")

    @Slot()
    def finish_job(self) -> None:
        thread = self.thread
        if thread is None:
            return
        result, error, cancelled = thread.outcome
        self.thread = None
        self.cancel.hide()
        self.progress.hide()
        if self.closing:
            self.close()
            return
        if cancelled:
            self.status.setText("操作已取消。")
        elif error:
            self.status.setText(error)
        elif isinstance(result[1], ScanResult):
            self.populate(*result)
        else:
            self.output, count = result
            self.open_result.show()
            self.status.setText(f"导出完成，共 {count} 个 DICOM 文件。")
        self.refresh_controls()

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.thread is not None:
            self.closing = True
            self.cancel_job()
            event.ignore()
        else:
            event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    app.setApplicationName("CT-cut")
    app.setApplicationVersion(__version__)
    app.styleHints().setColorScheme(Qt.ColorScheme.Light)
    app.setStyle("Fusion")
    app.setStyleSheet("""
        QMainWindow { background: #f3f6fa; }
        QLabel#title { font-size: 25px; font-weight: bold; color: #172843; }
        QLabel#muted { color: #4b5e75; }
        QTreeWidget { border: 1px solid #ced8e4; border-radius: 5px; }
        QTreeWidget::item { padding: 5px 2px; }
        QFrame#exportPanel { background: #e6edf6; border-radius: 6px; }
        QPushButton { padding: 5px 10px; }
        QPushButton#primary { font-weight: bold; padding: 9px 14px; }
        QPushButton#primary:enabled {
            background: #184888; color: white; border: 1px solid #184888;
            border-radius: 5px;
        }
        QPushButton#primary:hover { background: #245ca0; }
        QPushButton#primary:focus { border: 2px solid #284166; }
    """)
    window = MainWindow()
    window.show()
    return app.exec()
