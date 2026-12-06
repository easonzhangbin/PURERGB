"""Choose which engine drafts each selected photo contributes to a TIFF batch."""

from pathlib import Path

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog, QDialogButtonBox, QHeaderView, QLabel, QTableWidget, QTableWidgetItem, QVBoxLayout,
)

from .workflow_ui_model import ENGINES


class ExportEnginesDialog(QDialog):
    def __init__(self, photos, parent=None):
        super().__init__(parent)
        self.setWindowTitle("按照片选择导出版本")
        self.keys = [photo["id"] for photo in photos]
        layout = QVBoxLayout(self)
        layout.addWidget(QLabel("勾选每张照片要导出的引擎。整行留空时，跟随该照片当前的转换引擎。"))
        self.table = QTableWidget(len(photos), 2 + len(ENGINES))
        self.table.setAccessibleName("各照片的导出引擎")
        self.table.setHorizontalHeaderLabels(["照片", "当前引擎", *ENGINES.values()])
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        label_flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        for row, photo in enumerate(photos):
            path = Path(photo["base"]["raw"][0])
            for col, label in enumerate((path.stem, ENGINES[photo["engine"]])):
                item = QTableWidgetItem(label)
                item.setFlags(label_flags)
                item.setToolTip(str(path))
                self.table.setItem(row, col, item)
            for col, (engine, label) in enumerate(ENGINES.items(), 2):
                item = QTableWidgetItem()
                item.setData(Qt.ItemDataRole.AccessibleTextRole, f"{path.stem} · {label}")
                allowed = photo["source_mode"] != "bw" or engine == "native"
                if allowed:
                    item.setFlags(label_flags | Qt.ItemFlag.ItemIsUserCheckable)
                    selected = engine in (photo.get("export_engines") or ())
                    item.setCheckState(Qt.CheckState.Checked if selected else Qt.CheckState.Unchecked)
                else:
                    item.setFlags(Qt.ItemFlag.NoItemFlags)
                    item.setToolTip("黑白单张仅支持 NegPy 原生")
                self.table.setItem(row, col, item)
        layout.addWidget(self.table)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.button(QDialogButtonBox.StandardButton.Ok).setText("保存选择")
        buttons.button(QDialogButtonBox.StandardButton.Cancel).setText("取消")
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        self.resize(700, min(540, 156 + 34 * len(photos)))

    def choices(self):
        return {
            key: [engine for col, engine in enumerate(ENGINES, 2)
                  if self.table.item(row, col).checkState() == Qt.CheckState.Checked]
            for row, key in enumerate(self.keys)
        }
