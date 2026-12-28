"""Desktop interface for folder-based and single-image compositions."""

from __future__ import annotations

import codecs
import csv
import json
import os
import re
import sys
from datetime import datetime, timedelta
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from uuid import uuid4

from PySide6.QtCore import (
    QByteArray,
    QPoint,
    QProcess,
    QProcessEnvironment,
    QRegularExpression,
    QSize,
    Qt,
    QTimer,
    QUrl,
    Signal,
)
from PySide6.QtGui import (
    QCloseEvent,
    QDesktopServices,
    QFont,
    QFontDatabase,
    QIcon,
    QImageReader,
    QMouseEvent,
    QPixmap,
    QRegularExpressionValidator,
    QResizeEvent,
    QTextCursor,
)
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QStyle,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from compose_categories import (
    BUILTIN_CATEGORIES,
    AccessoryMetadata,
    load_categories,
    save_categories,
    template_fields,
)
from compose_prompt import (
    ACCESSORY_TRANSFER_PROMPT,
    CAR_PORTRAIT_PROMPT,
    DEFAULT_PROMPT,
    FACE_TRANSFER_PROMPT,
)
from compose_selection import variant_paths
from compose_v2_worker import preview_expression
from composition_plan import (
    IMAGE_TYPES,
    MINIMAX_REFERENCE_LIMIT,
    VIEW_ORDER,
    ReferenceGroup,
    load_reference_groups,
    name_and_view,
)
from project_config import MODEL_DIR, load_model_profile

PROJECT = Path(__file__).resolve().parent
CATEGORY_FILE = PROJECT / "configs" / "compose_custom_categories.yaml"
IMAGE_FILTER = "Изображения (" + " ".join(f"*{suffix}" for suffix in IMAGE_TYPES) + ")"
IMAGE_TIMING = re.compile(r"\[(\d+)/(\d+)\] (\S+) \| (saved|failed) in (\d+\.\d+) s")
STYLESHEET = """
QWidget { color: #17243A; }
QMainWindow, QWidget#window { background: #EDF2F8; }
QLabel#title { font-size: 30px; font-weight: 700; color: #112338; }
QLabel#subtitle, QLabel#hint { color: #53667D; }
QLabel#section { font-size: 16px; font-weight: 650; color: #152942; }
QFrame#panel { background: #FFFFFF; border: 1px solid #D7E1EC; border-radius: 12px; }
QFrame#portraitBox { background: #F1F6FC; border: 1px solid #DCE7F4; border-radius: 9px; }
QTabWidget::pane { border: 0; }
QTabBar::tab { background: #E1E9F3; border-radius: 7px; padding: 9px 18px; margin-right: 6px; color: #38536E; }
QTabBar::tab:selected { background: #193653; color: #FFFFFF; font-weight: 650; }
QPushButton { background: #F3F7FC; border: 1px solid #CDD9E8; border-radius: 7px; padding: 7px 12px; min-height: 16px; }
QPushButton:hover { background: #E5EFFB; border-color: #9BB6D4; }
QPushButton:disabled { background: #EDF2F7; color: #718197; }
QPushButton#primary { background: #1359C8; border-color: #1359C8; color: #FFFFFF; font-weight: 650; padding: 9px 20px; }
QPushButton#primary:hover { background: #1049A2; }
QPushButton#primary:disabled { background: #809BBB; border-color: #809BBB; }
QLineEdit, QComboBox, QPlainTextEdit, QListWidget {
    background: #FFFFFF; border: 1px solid #CEDAE8; border-radius: 7px; padding: 6px;
}
QLineEdit { min-height: 18px; }
QLineEdit:focus, QComboBox:focus, QPlainTextEdit:focus, QListWidget:focus {
    border-color: #4079C9;
}
QLineEdit:disabled, QComboBox:disabled { color: #6A7B8F; }
QLineEdit#sourceCount {
    color: #17243A; selection-color: #FFFFFF; selection-background-color: #1359C8;
}
QLabel#resultPreview { background: #F1F6FC; color: #53667D; border-radius: 8px; }
QListWidget::item { padding: 7px; }
QListWidget::item:selected { background: #DCEBFE; color: #173F6A; }
QTableWidget { background: #FFFFFF; alternate-background-color: #F3F7FC; border: 1px solid #D7E1EC; gridline-color: #E1E9F3; }
QHeaderView::section { background: #EAF1FA; color: #17243A; padding: 6px; border: 0; border-right: 1px solid #D7E1EC; }
QToolButton { color: #193653; padding: 5px; }
QScrollArea#folders, QWidget#folderRows { background: #FFFFFF; border: 0; }
QPlainTextEdit#log { background: #192A3D; color: #E1EDFA; border: 0; }
"""


def label(text: str, kind: str = "") -> QLabel:
    widget = QLabel(text)
    if kind:
        widget.setObjectName(kind)
    return widget


def choose_directory(parent: QWidget, field: QLineEdit) -> None:
    current = Path(field.text().strip()).expanduser()
    initial = current if field.text().strip() and current.is_dir() else PROJECT
    directory = QFileDialog.getExistingDirectory(parent, "Выбрать папку", str(initial))
    if directory:
        field.setText(str(Path(directory)))
        field.editingFinished.emit()


def folder_picker(parent: QWidget, field: QLineEdit) -> QPushButton:
    button = QPushButton("Обзор…")
    button.clicked.connect(lambda: choose_directory(parent, field))
    return button


def panel(extra: str = "panel") -> tuple[QFrame, QVBoxLayout]:
    frame = QFrame()
    frame.setObjectName(extra)
    if extra == "portraitBox":
        frame.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
    layout = QVBoxLayout(frame)
    layout.setContentsMargins(17, 15, 17, 15)
    layout.setSpacing(10)
    return frame, layout


def count_field(accessible_name: str) -> QLineEdit:
    field = QLineEdit("1")
    field.setObjectName("sourceCount")
    field.setFixedWidth(85)
    field.setAlignment(Qt.AlignmentFlag.AlignCenter)
    field.setPlaceholderText("Число")
    field.setValidator(QRegularExpressionValidator(QRegularExpression(r"[1-9][0-9]{0,5}"), field))
    field.setAccessibleName(accessible_name)
    return field


def count_value(field: QLineEdit) -> int:
    return int(field.text()) if field.hasAcceptableInput() else 0


class PhotoField(QWidget):
    changed = Signal()

    def __init__(self, placeholder: str, dialog_title: str = "Выбрать фото"):
        super().__init__()
        self.dialog_title = dialog_title
        self.preview_size = 64
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.preview = QLabel()
        self.preview.setFixedSize(self.preview_size, self.preview_size)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.hide()
        self.path = QLineEdit()
        self.path.setReadOnly(True)
        self.path.setPlaceholderText(placeholder)
        choose = QPushButton("Выбрать фото…")
        choose.clicked.connect(self.choose)
        layout.addWidget(self.preview)
        layout.addWidget(self.path, 1)
        layout.addWidget(choose)

    def choose(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, self.dialog_title, str(PROJECT), IMAGE_FILTER)
        if filename:
            self.set_path(filename)

    def set_path(self, filename: str) -> None:
        self.path.setText(str(Path(filename)))
        self.preview.setPixmap(thumbnail(filename, self.preview_size))
        self.preview.show()
        self.changed.emit()

    def value(self) -> str:
        return self.path.text().strip()


class DirectoryRow(QWidget):
    changed = Signal()

    def __init__(self, placeholder: str):
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        self.path = QLineEdit()
        self.path.setPlaceholderText(placeholder)
        self.path.textChanged.connect(lambda: self.changed.emit())
        self.count = count_field("Количество объектов")
        self.count.textChanged.connect(lambda: self.changed.emit())
        layout.addWidget(self.path, 1)
        layout.addWidget(folder_picker(self, self.path))
        layout.addWidget(self.count)

    def argument(self) -> tuple[str, str]:
        directory = self.path.text().strip()
        if not directory or not Path(directory).expanduser().is_dir():
            raise ValueError(f"Укажи существующую папку. {directory}")
        count = self.quantity()
        if not count:
            raise ValueError(f"Введи количество объектов для папки {directory}.")
        return str(Path(directory).expanduser().resolve()), str(count)

    def quantity(self) -> int:
        return count_value(self.count)


class SelectAllCheckBox(QCheckBox):
    def nextCheckState(self) -> None:
        self.setChecked(self.checkState() != Qt.CheckState.Checked)


class AccessoryRow(QWidget):
    changed = Signal()

    def __init__(self, categories: dict):
        super().__init__()
        self.categories = categories
        self.document = None
        self.dirty = False
        self.visible_columns: list[str] = []
        self.groups_by_image: dict[Path, ReferenceGroup] = {}
        self.selected_images: set[Path] | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        row = QHBoxLayout()
        self.arrow = QToolButton()
        self.arrow.setArrowType(Qt.ArrowType.RightArrow)
        self.arrow.setCheckable(True)
        self.arrow.setAccessibleName("Развернуть изображения и метаданные")
        self.arrow.toggled.connect(self.toggle_details)
        row.addWidget(self.arrow)
        self.category = QComboBox()
        self.category.setMinimumWidth(142)
        self.category.setAccessibleName("Категория аксессуара")
        self.refresh_categories()
        self.category.currentIndexChanged.connect(self.change_category)
        row.addWidget(self.category)
        self.directory = DirectoryRow("Папка с аксессуарами")
        self.directory.path.editingFinished.connect(self.change_directory)
        self.directory.count.textChanged.connect(lambda: self.changed.emit())
        row.addWidget(self.directory, 1)
        self.remove = QPushButton("−")
        self.remove.setFixedWidth(34)
        self.remove.setAccessibleName("Убрать папку")
        row.addWidget(self.remove)
        layout.addLayout(row)
        self.details, details_layout = panel()
        self.details.hide()
        layout.addWidget(self.details)
        actions = QHBoxLayout()
        self.details_label = label("", "hint")
        actions.addWidget(self.details_label, 1)
        self.auto_select = QPushButton("Автовыбор")
        self.auto_select.setToolTip("Вернуться к автовыбору и подставить число всех доступных аксессуаров")
        self.auto_select.clicked.connect(self.reset_selection)
        actions.addWidget(self.auto_select)
        self.add_field = QPushButton("+ Столбец")
        self.add_field.clicked.connect(self.add_column)
        actions.addWidget(self.add_field)
        self.remove_field = QPushButton("− Столбец")
        self.remove_field.clicked.connect(self.remove_column)
        actions.addWidget(self.remove_field)
        self.save_button = QPushButton("Сохранить CSV")
        self.save_button.clicked.connect(self.save)
        actions.addWidget(self.save_button)
        details_layout.addLayout(actions)
        self.table = QTableWidget()
        self.table.setMinimumHeight(205)
        self.table.setMaximumHeight(355)
        self.table.setAlternatingRowColors(True)
        self.table.setIconSize(QSize(72, 54))
        self.table.verticalHeader().setDefaultSectionSize(58)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        self.select_all = SelectAllCheckBox(header.viewport())
        self.select_all.setAccessibleName("Выбрать все аксессуары")
        self.select_all.setToolTip("Отметить или снять галочки у всех аксессуаров")
        self.select_all.clicked.connect(self.select_all_items)
        header.geometriesChanged.connect(self.position_select_all)
        header.sectionResized.connect(self.position_select_all)
        self.table.horizontalScrollBar().valueChanged.connect(self.position_select_all)
        self.table.cellChanged.connect(self.update_cell)
        details_layout.addWidget(self.table)

    def refresh_categories(self) -> None:
        selected = self.category.currentData()
        self.category.blockSignals(True)
        self.category.clear()
        self.category.addItem("Авто", "")
        for key, category in self.categories.items():
            self.category.addItem(category["name"], key)
        self.category.setCurrentIndex(max(0, self.category.findData(selected)))
        self.category.blockSignals(False)

    def can_discard(self) -> bool:
        if not self.dirty:
            return True
        return QMessageBox.question(
            self, "Изменения CSV", "Отбросить несохранённые изменения метаданных?",
            QMessageBox.StandardButton.Discard | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        ) == QMessageBox.StandardButton.Discard

    def change_directory(self) -> None:
        path = self.directory.path.text().strip()
        if self.document and path and self.document.directory == Path(path).expanduser().resolve():
            return
        if self.document is not None and not self.can_discard():
            self.directory.path.blockSignals(True)
            self.directory.path.setText(str(self.document.directory))
            self.directory.path.blockSignals(False)
            return
        self.document = None
        self.dirty = False
        self.groups_by_image.clear()
        try:
            if path and Path(path).expanduser().is_dir():
                self.document = AccessoryMetadata(Path(path).expanduser())
                self.load_groups()
        except (OSError, ValueError, csv.Error) as exc:
            QMessageBox.warning(self, "Метаданные", str(exc))
        self.clear_selection()
        self.category.blockSignals(True)
        category = self.document.detect(self.categories) if self.document else ""
        self.category.setCurrentIndex(max(0, self.category.findData(category)))
        self.category.blockSignals(False)
        self.change_category()

    def change_category(self) -> None:
        if self.document and self.document.snapshot is None and (key := self.active_category()):
            columns = self.document.columns
            columns.extend(field for field in self.categories[key]["columns"] if field not in columns)
        if self.arrow.isChecked():
            self.fill_table()
        self.changed.emit()

    def active_category(self) -> str:
        return self.category.currentData() or (self.document.detect(self.categories) if self.document else "")

    def toggle_details(self, open_: bool) -> None:
        self.arrow.setArrowType(Qt.ArrowType.DownArrow if open_ else Qt.ArrowType.RightArrow)
        self.details.setVisible(open_)
        if open_:
            self.fill_table()

    def load_groups(self) -> None:
        self.groups_by_image = {
            path: group
            for group in load_reference_groups(self.document.directory)
            for _, path in group.frames
        }
        if self.selected_images is not None:
            self.selected_images = {
                path for path, group in self.groups_by_image.items()
                if all(frame in self.selected_images for _, frame in group.frames)
            }

    def available_count(self) -> int:
        return len(set(self.groups_by_image.values()))

    def clear_selection(self) -> None:
        self.selected_images = None
        self.directory.count.setReadOnly(False)
        self.directory.count.setToolTip("Число аксессуаров из папки. По умолчанию используются все доступные.")
        self.directory.count.setText(str(self.available_count()) if self.document is not None else "1")

    def reset_selection(self) -> None:
        self.clear_selection()
        self.sync_selection()
        self.changed.emit()

    def select_all_items(self, checked: bool) -> None:
        self.selected_images = set(self.groups_by_image) if checked else set()
        self.sync_selection()
        self.changed.emit()

    def position_select_all(self) -> None:
        header = self.table.horizontalHeader()
        box = self.select_all
        box.adjustSize()
        x = header.sectionViewportPosition(0) + (header.sectionSize(0) - box.width()) // 2
        box.move(x, (header.height() - box.height()) // 2)

    def sync_selection(self) -> None:
        selected = self.groups_by_image if self.selected_images is None else self.selected_images
        self.table.blockSignals(True)
        if self.document:
            for row, path in enumerate(self.document.images):
                if item := self.table.item(row, 0):
                    item.setCheckState(Qt.CheckState.Checked if path.resolve() in selected else Qt.CheckState.Unchecked)
        self.table.blockSignals(False)
        selected_count = len({self.groups_by_image[path] for path in selected})
        if self.selected_images is not None:
            self.directory.count.setReadOnly(True)
            self.directory.count.setToolTip("Число отмеченных аксессуаров")
            self.directory.count.setText(str(selected_count))
        total = self.available_count()
        if self.document:
            message = (f"Доступно {total} · автовыбор" if self.selected_images is None
                       else f"Выбрано {selected_count} из {total}")
            if self.dirty:
                message += " · есть правки CSV"
            self.details_label.setText(message)
        self.auto_select.setEnabled(self.selected_images is not None)
        self.select_all.setEnabled(bool(total))
        state = Qt.CheckState.Unchecked
        if selected_count:
            state = Qt.CheckState.Checked if selected_count == total else Qt.CheckState.PartiallyChecked
        self.select_all.setCheckState(state)
        self.position_select_all()

    def fill_table(self) -> None:
        doc = self.document
        category = self.categories.get(self.active_category(), {})
        self.table.blockSignals(True)
        self.table.clear()
        columns = []
        if doc:
            preferred = ["file_name", *category.get("columns", [])]
            columns = list(dict.fromkeys([*(field for field in preferred if field in doc.columns), *doc.columns]))
        self.visible_columns = columns
        self.table.setColumnCount(len(columns) + 2)
        self.table.setHorizontalHeaderLabels(["", "Изображение", *columns])
        self.table.setRowCount(len(doc.images) if doc else 0)
        if doc:
            self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Fixed)
            self.table.setColumnWidth(0, 35)
            self.table.setColumnWidth(1, 101)
            self.table.setColumnWidth(2, 157)
            for index, (image, row) in enumerate(zip(doc.images, doc.image_rows, strict=True)):
                pick = QTableWidgetItem()
                if image.resolve() in self.groups_by_image:
                    pick.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable)
                else:
                    pick.setFlags(Qt.ItemFlag.NoItemFlags)
                    pick.setToolTip("Этот кадр не входит в доступные аксессуары. Проверь комплектность ракурсов.")
                self.table.setItem(index, 0, pick)
                thumbnail_item = QTableWidgetItem(QIcon(thumbnail(str(image), 70)), "")
                thumbnail_item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.table.setItem(index, 1, thumbnail_item)
                for column, field in enumerate(columns, 2):
                    cell = QTableWidgetItem(row.get(field) or "")
                    if field in {"file_name", "reference_kind"}:
                        cell.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                    self.table.setItem(index, column, cell)
            self.details_label.setToolTip(str(doc.path))
        else:
            self.details_label.setText("Выбери папку с изображениями")
        self.table.blockSignals(False)
        for button in (self.add_field, self.remove_field, self.save_button):
            button.setEnabled(doc is not None)
        self.save_button.setText("Создать CSV" if doc and doc.snapshot is None else "Сохранить CSV")
        self.sync_selection()

    def update_cell(self, row: int, column: int) -> None:
        if self.document is None:
            return
        if column == 0:
            group = self.groups_by_image.get(self.document.images[row].resolve())
            if group is None:
                return
            if self.selected_images is None:
                self.selected_images = set(self.groups_by_image)
            frames = {path for _, path in group.frames}
            if self.table.item(row, column).checkState() == Qt.CheckState.Checked:
                self.selected_images.update(frames)
            else:
                self.selected_images.difference_update(frames)
            self.sync_selection()
            self.changed.emit()
        elif column >= 2:
            self.document.image_rows[row][self.visible_columns[column - 2]] = self.table.item(row, column).text()
            self.dirty = True
            self.sync_selection()

    def add_column(self) -> None:
        name, ok = QInputDialog.getText(self, "Добавить столбец", "Название")
        name = name.strip()
        if ok and self.document:
            if not name or name in self.document.columns:
                QMessageBox.warning(self, "Столбец CSV", "Укажи новое непустое название.")
                return
            self.document.columns.append(name)
            self.dirty = True
            self.fill_table()

    def remove_column(self) -> None:
        if not self.document:
            return
        fields = [field for field in self.document.columns if field not in {"file_name", "reference_kind"}]
        if not fields:
            return
        name, ok = QInputDialog.getItem(self, "Удалить столбец", "Столбец", fields, 0, False)
        if ok:
            self.document.columns.remove(name)
            for row in self.document.rows:
                row.pop(name, None)
            self.dirty = True
            self.fill_table()

    def save(self) -> None:
        doc = self.document
        if doc is None:
            return
        if key := self.active_category():
            doc.apply_category(key)
        previous_max = self.available_count()
        try:
            doc.save()
            self.load_groups()
        except (OSError, ValueError, csv.Error) as exc:
            QMessageBox.warning(self, "Сохранение CSV", str(exc))
            return
        current_max = self.available_count()
        if self.selected_images is None and self.directory.quantity() >= min(previous_max, current_max):
            self.directory.count.setText(str(current_max))
        self.dirty = False
        self.fill_table()
        self.changed.emit()

    def source(self) -> dict | None:
        text = self.directory.path.text().strip()
        path = Path(text).expanduser()
        if text and path.is_dir() and (self.document is None or self.document.directory != path.resolve()):
            self.change_directory()
        if self.selected_images == set():
            return None
        directory, count = self.directory.argument()
        if self.dirty:
            raise ValueError(f"Сохрани изменения CSV для папки {directory}.")
        source = {"role": "accessory", "directory": directory, "count": int(count), "category": self.active_category()}
        if self.selected_images is not None:
            source["selected_files"] = sorted(str(path) for path in self.selected_images)
        return source


class FolderInputs(QWidget):
    changed = Signal()

    def __init__(self, categories: dict):
        super().__init__()
        self.categories = categories
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        anchor, anchor_layout = panel("portraitBox")
        anchor_layout.addWidget(label("Якорная папка с портретами", "section"))
        self.anchor = DirectoryRow("Папка с лицами")
        self.anchor.changed.connect(self.changed.emit)
        anchor_layout.addWidget(self.anchor)
        layout.addWidget(anchor)
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("Папки с аксессуарами", "section"), 1)
        add = QPushButton("Добавить папку")
        add.clicked.connect(self.add_source)
        toolbar.addWidget(add)
        new_category = QPushButton("Добавить категорию…")
        new_category.clicked.connect(self.add_category)
        toolbar.addWidget(new_category)
        layout.addLayout(toolbar)
        hint = label("В каждой строке выбери папку и число объектов. Два ракурса считаются одним объектом.", "hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.scroll = QScrollArea()
        self.scroll.setObjectName("folders")
        self.scroll.setWidgetResizable(True)
        self.rows_widget = QWidget()
        self.rows_widget.setObjectName("folderRows")
        self.rows_layout = QVBoxLayout(self.rows_widget)
        self.rows_layout.setContentsMargins(0, 0, 0, 0)
        self.rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.scroll.setWidget(self.rows_widget)
        layout.addWidget(self.scroll, 1)
        self.rows: list[AccessoryRow] = []
        self.add_source()

    def add_source(self) -> None:
        row = AccessoryRow(self.categories)
        row.changed.connect(self.changed.emit)
        row.remove.clicked.connect(lambda: self.remove_source(row))
        self.rows_layout.addWidget(row)
        self.rows.append(row)
        self.changed.emit()

    def remove_source(self, row: AccessoryRow) -> None:
        if not row.can_discard():
            return
        self.rows.remove(row)
        self.rows_layout.removeWidget(row)
        row.deleteLater()
        self.changed.emit()

    def total(self) -> int:
        return prod(row.quantity() for row in self.active_directories())

    def ready(self) -> bool:
        return all(row.path.text().strip() and row.quantity() for row in self.active_directories())

    def active_directories(self) -> list[DirectoryRow]:
        return [self.anchor, *(row.directory for row in self.rows if row.selected_images != set())]

    def sources(self) -> list[dict]:
        directory, count = self.anchor.argument()
        sources = [{"role": "anchor", "directory": directory, "count": int(count)}]
        sources.extend(source for row in self.rows if (source := row.source()) is not None)
        return sources

    def add_category(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Новая категория")
        dialog.resize(510, 325)
        layout = QVBoxLayout(dialog)
        name = QLineEdit()
        columns = QLineEdit()
        columns.setPlaceholderText("tattoo_name, color, placement")
        template = QPlainTextEdit("Use {image} as a reference.")
        for title, field in (("Название", name), ("Столбцы CSV через запятую", columns),
                             ("Шаблон промпта с полями в фигурных скобках", template)):
            layout.addWidget(label(title))
            layout.addWidget(field)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        layout.addWidget(buttons)
        buttons.rejected.connect(dialog.reject)

        def save() -> None:
            title = name.text().strip()
            key = re.sub(r"\W+", "_", title.casefold()).strip("_")
            fields = list(dict.fromkeys(part.strip() for part in columns.text().split(",") if part.strip()))
            prompt = template.toPlainText().strip()
            try:
                if not key or key in self.categories:
                    raise ValueError("Укажи новое название категории.")
                missing = template_fields(prompt) - {*fields, "image", "file_name", "item_id", "view", "reference_kind"}
                if missing:
                    raise ValueError("Добавь столбцы для полей шаблона: " + ", ".join(sorted(missing)))
                if not prompt:
                    raise ValueError("Введи шаблон промпта.")
                stored = load_categories(CATEGORY_FILE)
                if key in stored:
                    raise ValueError("Категория уже сохранена в другом окне.")
                merged = {**stored, key: {"name": title, "columns": fields, "template": prompt}}
                save_categories(CATEGORY_FILE, merged)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(dialog, "Новая категория", str(exc))
                return
            self.categories.update(merged)
            for row in self.rows:
                row.refresh_categories()
            self.changed.emit()
            dialog.accept()

        buttons.accepted.connect(save)
        dialog.exec()


def thumbnail(filename: str, size: int) -> QPixmap:
    reader = QImageReader(filename)
    reader.setAutoTransform(True)
    dimensions = reader.size()
    if dimensions.isValid():
        reader.setScaledSize(dimensions.scaled(QSize(size, size), Qt.AspectRatioMode.KeepAspectRatio))
    return QPixmap.fromImage(reader.read())


class FileInputs(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        anchor, anchor_layout = panel("portraitBox")
        anchor_layout.addWidget(label("Якорный портрет", "section"))
        picker = QHBoxLayout()
        self.preview = QLabel()
        self.preview.setFixedSize(64, 64)
        self.preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview.hide()
        self.portrait = QLineEdit()
        self.portrait.setReadOnly(True)
        self.portrait.setPlaceholderText("Выбери фото человека")
        self.portrait.textChanged.connect(lambda: self.changed.emit())
        choose = QPushButton("Выбрать фото…")
        choose.clicked.connect(self.choose_portrait)
        picker.addWidget(self.preview)
        picker.addWidget(self.portrait, 1)
        picker.addWidget(choose)
        anchor_layout.addLayout(picker)
        layout.addWidget(anchor)
        toolbar = QHBoxLayout()
        toolbar.addWidget(label("Референсы аксессуаров", "section"), 1)
        add = QPushButton("Добавить аксессуар…")
        add.clicked.connect(self.choose_accessory)
        toolbar.addWidget(add)
        layout.addLayout(toolbar)
        hint = label("За один раз выбери одно фото или два ракурса одного аксессуара.", "hint")
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.list = QListWidget()
        self.list.setIconSize(QSize(46, 46))
        self.list.setMinimumHeight(56)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        layout.addWidget(self.list, 1)
        actions = QHBoxLayout()
        self.file_count = label("Файлы для запроса  0", "hint")
        actions.addWidget(self.file_count, 1)
        self.remove = QPushButton("Убрать выбранный")
        self.remove.setEnabled(False)
        self.remove.clicked.connect(self.remove_accessory)
        self.list.currentItemChanged.connect(lambda current, previous: self.remove.setEnabled(current is not None))
        actions.addWidget(self.remove)
        layout.addLayout(actions)
        self.changed.connect(lambda: self.file_count.setText(f"Файлы для запроса  {self.count()}"))

    def choose_portrait(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(self, "Выбрать портрет", str(PROJECT), IMAGE_FILTER)
        if filename:
            self.portrait.setText(str(Path(filename)))
            self.preview.setPixmap(thumbnail(filename, 64))
            self.preview.show()

    def choose_accessory(self) -> None:
        filenames, _ = QFileDialog.getOpenFileNames(self, "Выбрать фото одного аксессуара", str(PROJECT), IMAGE_FILTER)
        if not filenames:
            return
        if len(filenames) > 2:
            QMessageBox.information(self, "Ракурсы аксессуара", "Выбери одно фото или два ракурса одного аксессуара.")
            return
        self.add_accessory(filenames)

    def add_accessory(self, filenames: list[str]) -> None:
        paths = sorted(filenames, key=lambda filename: VIEW_ORDER.get(name_and_view(Path(filename))[1], 2))
        item = QListWidgetItem(QIcon(thumbnail(paths[0], 46)), "  +  ".join(Path(path).name for path in paths))
        item.setData(Qt.ItemDataRole.UserRole, paths)
        item.setToolTip("\n".join(paths))
        self.list.addItem(item)
        self.list.setCurrentItem(item)
        self.changed.emit()

    def remove_accessory(self) -> None:
        if self.list.currentRow() >= 0:
            self.list.takeItem(self.list.currentRow())
            self.changed.emit()

    def accessories(self) -> list[list[str]]:
        return [self.list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.list.count())]

    def count(self) -> int:
        return int(bool(self.portrait.text())) + sum(map(len, self.accessories()))


class AccessoryTransferInputs(QWidget):
    changed = Signal()

    def __init__(self, categories: dict):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        target, target_layout = panel("portraitBox")
        target_layout.addWidget(label("Целевое фото (человек, на которого переносим)", "section"))
        self.target = PhotoField("Выбери селфи целевого человека", "Выбрать целевое фото")
        self.target.changed.connect(self.changed.emit)
        target_layout.addWidget(self.target)
        layout.addWidget(target)
        source, source_layout = panel("portraitBox")
        source_layout.addWidget(label("Исходное фото (человек с аксессуаром)", "section"))
        self.source = PhotoField("Выбери селфи человека с аксессуаром", "Выбрать исходное фото")
        self.source.changed.connect(self.changed.emit)
        source_layout.addWidget(self.source)
        layout.addWidget(source)
        accessory, accessory_layout = panel("portraitBox")
        accessory_layout.addWidget(label("Аксессуары из списка", "section"))
        self.list = QListWidget()
        self.list.setAccessibleName("Аксессуары для переноса")
        self.list.setMinimumHeight(56)
        self.list.setMaximumHeight(180)
        self.list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self.list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        seen = set()
        for key, category in categories.items():
            if key in {"skin_feature", "face_tattoo"}:
                continue
            name = str(category.get("name") or key).strip()
            if name and name.casefold() not in seen:
                seen.add(name.casefold())
                item = QListWidgetItem(name)
                item.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable
                )
                item.setCheckState(Qt.CheckState.Unchecked)
                item.setData(Qt.ItemDataRole.UserRole, name)
                self.list.addItem(item)
        self.list.itemChanged.connect(lambda item: self.changed.emit())
        accessory_layout.addWidget(self.list)
        self.custom = QLineEdit()
        self.custom.setAccessibleName("Другие аксессуары")
        self.custom.setPlaceholderText("Другие аксессуары через запятую")
        self.custom.textChanged.connect(lambda text: self.changed.emit())
        accessory_layout.addWidget(self.custom)
        hint = label(
            "Отметь один или несколько аксессуаров. Их названия подставляются в промпт. Файлы аксессуаров не "
            "отправляются.",
            "hint",
        )
        hint.setWordWrap(True)
        accessory_layout.addWidget(hint)
        layout.addWidget(accessory)
        layout.addStretch(1)

    def accessory_names(self) -> list[str]:
        names = [
            str(item.data(Qt.ItemDataRole.UserRole))
            for item in (self.list.item(i) for i in range(self.list.count()))
            if item.checkState() == Qt.CheckState.Checked
        ]
        names.extend(part.strip() for part in self.custom.text().split(",") if part.strip())
        seen = set()
        unique = []
        for name in names:
            key = name.casefold()
            if key not in seen:
                seen.add(key)
                unique.append(name)
        return unique

    def ready(self) -> bool:
        return bool(self.target.value() and self.source.value() and self.accessory_names())


class FaceTransferInputs(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        target, target_layout = panel("portraitBox")
        target_layout.addWidget(label("Целевое фото (чью внешность сохраняем)", "section"))
        self.target = PhotoField("Выбери селфи, на которое переносим лицо", "Выбрать целевое фото")
        self.target.changed.connect(self.changed.emit)
        target_layout.addWidget(self.target)
        layout.addWidget(target)
        source, source_layout = panel("portraitBox")
        source_layout.addWidget(label("Исходное фото (откуда переносим лицо)", "section"))
        self.source = PhotoField("Выбери селфи с нужным лицом", "Выбрать исходное фото")
        self.source.changed.connect(self.changed.emit)
        source_layout.addWidget(self.source)
        layout.addWidget(source)
        layout.addStretch(1)

    def ready(self) -> bool:
        return bool(self.target.value() and self.source.value())


class CarPortraitInputs(QWidget):
    changed = Signal()

    def __init__(self):
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        portrait, portrait_layout = panel("portraitBox")
        portrait_layout.addWidget(label("Выбранное лицо", "section"))
        self.portrait = PhotoField("Выбери селфи человека", "Выбрать фото лица")
        self.portrait.changed.connect(self.changed.emit)
        portrait_layout.addWidget(self.portrait)
        layout.addWidget(portrait)
        layout.addStretch(1)

    def ready(self) -> bool:
        return bool(self.portrait.value())


class ResultPreview(QLabel):
    image_clicked = Signal()
    side_margin_clicked = Signal()

    def __init__(self) -> None:
        super().__init__("Здесь появится готовый портрет")
        self.image = QPixmap()
        self.setObjectName("resultPreview")
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.setContentsMargins(8, 8, 8, 8)

    def display(self, path: Path | None, message: str) -> None:
        self.image = QPixmap() if path is None else QPixmap(str(path))
        if self.image.isNull():
            self.setText(message if path is None else "Не удалось открыть сохранённый PNG")
        else:
            self.fit_image()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        self.fit_image()

    def fit_image(self) -> None:
        if not self.image.isNull():
            self.setPixmap(self.image.scaled(
                self.contentsRect().size(), Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            ))

    def mousePressEvent(self, event: QMouseEvent) -> None:
        pixmap = self.pixmap()
        if event.button() == Qt.MouseButton.LeftButton and not pixmap.isNull():
            image_rect = QStyle.alignedRect(self.layoutDirection(), self.alignment(),
                                            pixmap.deviceIndependentSize().toSize(), self.contentsRect())
            point = event.position().toPoint()
            if image_rect.contains(point):
                self.image_clicked.emit()
            elif point.x() < image_rect.left() or point.x() > image_rect.right():
                self.side_margin_clicked.emit()
            event.accept()
            return
        super().mousePressEvent(event)


class ResultPanel(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        toolbar = QHBoxLayout()
        self.title = label("Текущая генерация", "section")
        toolbar.addWidget(self.title, 1)
        self.current = QPushButton("Текущая генерация")
        self.current.hide()
        toolbar.addWidget(self.current)
        self.history = QPushButton("Предыдущие генерации")
        toolbar.addWidget(self.history)
        layout.addLayout(toolbar)
        controls = QHBoxLayout()
        self.prompt_button = QPushButton("Промпт")
        self.prompt_button.setCheckable(True)
        self.prompt_button.setEnabled(False)
        controls.addWidget(self.prompt_button)
        self.edit_button = QPushButton("Настроить промпт")
        controls.addWidget(self.edit_button)
        controls.addStretch()
        layout.addLayout(controls)
        self.preview = ResultPreview()
        self.preview.image_clicked.connect(self.open_fullscreen)
        self.prompt = QPlainTextEdit()
        self.prompt.setReadOnly(True)
        self.prompt.setAccessibleName("Промпт выбранного результата")
        self.center = QStackedWidget()
        self.center.addWidget(self.preview)
        self.center.addWidget(self.prompt)
        self.prompt_button.toggled.connect(self.toggle_prompt)
        self.edit_button.clicked.connect(self.toggle_editor)
        layout.addWidget(self.center, 1)
        self.strip = QListWidget()
        self.strip.setFlow(QListWidget.Flow.LeftToRight)
        self.strip.setWrapping(False)
        self.strip.setIconSize(QSize(82, 82))
        self.strip.setFixedHeight(121)
        self.strip.setHorizontalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.strip.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.strip.setAccessibleName("Готовые изображения")
        self.strip.currentItemChanged.connect(self.change_variant)
        self.strip.horizontalScrollBar().valueChanged.connect(self.load_visible_thumbnails)
        layout.addWidget(self.strip)
        self.items: dict[Path, QListWidgetItem] = {}
        self.browsing_history = False
        self.preview.display(None, "Здесь появятся изображения текущей генерации")

    def toggle_prompt(self, checked: bool) -> None:
        self.center.setCurrentWidget(self.prompt if checked else self.preview)
        self.prompt_button.setText("Изображение" if checked else "Промпт")
        self.edit_button.setText("Настроить промпт")

    def open_fullscreen(self) -> None:
        dialog = QDialog(self)
        dialog.setWindowTitle("Просмотр изображения")
        dialog.setStyleSheet("QDialog { background: black; } QLabel#resultPreview { background: black; border-radius: 0; }")
        layout = QVBoxLayout(dialog)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        preview = ResultPreview()
        preview.setContentsMargins(32, 0, 32, 0)
        preview.side_margin_clicked.connect(dialog.reject)
        layout.addWidget(preview, 1)

        def display(item: QListWidgetItem | None) -> None:
            path = Path(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None
            preview.display(path, "")

        display(self.strip.currentItem())
        self.strip.currentItemChanged.connect(display)
        layout.addWidget(self.strip)
        self.strip.show()
        dialog.setWindowState(Qt.WindowState.WindowFullScreen)
        QTimer.singleShot(0, self.load_visible_thumbnails)
        try:
            dialog.exec()
        finally:
            self.strip.currentItemChanged.disconnect(display)
            self.layout().addWidget(self.strip)
            self.strip.show()
            QTimer.singleShot(0, self.load_visible_thumbnails)
            dialog.deleteLater()

    def toggle_editor(self) -> None:
        if self.center.currentIndex() == 2:
            self.toggle_prompt(False)
        else:
            self.prompt_button.setChecked(False)
            self.center.setCurrentIndex(2)
            self.edit_button.setText("К изображению")

    def show_run(self, paths: list[Path], message: str, *, history_name: str = "") -> None:
        self.browsing_history = bool(history_name)
        self.current.setVisible(self.browsing_history)
        self.title.setText(history_name or "Текущая генерация")
        self.prompt_button.setChecked(False)
        self.prompt_button.setEnabled(False)
        self.toggle_prompt(False)
        self.items.clear()
        self.strip.clear()
        self.prompt.clear()
        self.preview.display(None, message)
        self.add_images(paths)

    def add_images(self, paths: list[Path]) -> None:
        latest = None
        for path in paths:
            path = path.resolve()
            if path in self.items:
                latest = self.items[path]
                continue
            item = QListWidgetItem()
            item.setSizeHint(QSize(94, 92))
            item.setToolTip(path.name)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.items[path] = item
            self.strip.addItem(item)
            latest = item
        if latest is not None and self.strip.currentItem() is None:
            self.strip.setCurrentItem(latest)
            self.strip.scrollToItem(latest)
        if self.isVisible():
            QTimer.singleShot(0, self.load_visible_thumbnails)

    def showEvent(self, event) -> None:
        super().showEvent(event)
        QTimer.singleShot(0, self.load_visible_thumbnails)

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        QTimer.singleShot(0, self.load_visible_thumbnails)

    def load_visible_thumbnails(self) -> None:
        width = self.strip.viewport().width()
        first = self.strip.indexAt(QPoint(10, 32)).row()
        if first < 0:
            first = self.strip.horizontalScrollBar().value() // 94
        for index in range(first, min(self.strip.count(), first + width // 94 + 3)):
            item = self.strip.item(index)
            if item.icon().isNull():
                filename = item.data(Qt.ItemDataRole.UserRole)
                item.setIcon(QIcon(thumbnail(filename, 82)))

    def change_variant(self, item: QListWidgetItem | None, _previous: QListWidgetItem | None) -> None:
        if item is None:
            return
        from PIL import Image

        path = Path(item.data(Qt.ItemDataRole.UserRole))
        self.preview.display(path, "")
        self.prompt_button.setEnabled(True)
        prompt = ""
        try:
            with Image.open(path) as image:
                prompt = image.info.get("prompt", "")
            if not prompt:
                manifest = path.parent.parent / "metadata.csv"
                if manifest.is_file():
                    with manifest.open(encoding="utf-8-sig", newline="") as file:
                        prompt = next((row.get("prompt", "") for row in csv.DictReader(file)
                                       if (manifest.parent / row.get("file_name", "")).resolve() == path), "")
        except (OSError, ValueError, csv.Error):
            pass
        self.prompt.setPlainText(prompt or "Для этого изображения промпт не сохранён.")


class ModePage(QWidget):
    def __init__(
        self, inputs: QWidget, output: Path, output_hint: str,
        default_prompt: str = DEFAULT_PROMPT,
    ):
        super().__init__()
        self.default_prompt = default_prompt
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 12, 0, 0)
        layout.setSpacing(14)
        self.inputs = inputs
        left, left_layout = panel()
        left_layout.addWidget(inputs, 1)
        layout.addWidget(left, 1)
        right, right_layout = panel()
        self.gallery = ResultPanel()
        self.current_images: list[Path] = []
        right_layout.addWidget(self.gallery, 1)
        prompt_panel = QWidget()
        prompt_layout = QVBoxLayout(prompt_panel)
        prompt_layout.setContentsMargins(0, 0, 0, 0)
        prompt_layout.setSpacing(10)
        prompt_toolbar = QHBoxLayout()
        self.gallery.center.addWidget(prompt_panel)
        prompt_toolbar.addWidget(label("Промпт", "section"), 1)
        reset = QPushButton("Вернуть исходный")
        reset.clicked.connect(lambda: self.prompt.setPlainText(self.default_prompt))
        prompt_toolbar.addWidget(reset)
        prompt_layout.addLayout(prompt_toolbar)
        self.prompt = QPlainTextEdit(default_prompt)
        self.prompt.setAccessibleName("Промпт")
        self.prompt.setToolTip("Задай общие инструкции для портрета. Compose сам подпишет изображения и добавит инструкции для выбранных референсов.")
        self.prompt_stack = QStackedWidget()
        self.prompt_stack.addWidget(self.prompt)
        self.expression = QPlainTextEdit()
        self.expression.setReadOnly(True)
        self.expression.setFont(QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont))
        self.expression.setAccessibleName("Промпт с метаданными")
        self.prompt_stack.addWidget(self.expression)
        prompt_layout.addWidget(self.prompt_stack, 1)
        self.use_accessory_prompt = QCheckBox("Промпт с метаданными")
        self.use_accessory_prompt.setToolTip("Показать первый итоговый промпт с полями и значениями из CSV")
        self.use_accessory_prompt.toggled.connect(lambda checked: self.prompt_stack.setCurrentIndex(int(checked)))
        self.use_accessory_prompt.toggled.connect(reset.setDisabled)
        prompt_layout.addWidget(self.use_accessory_prompt, alignment=Qt.AlignmentFlag.AlignRight)
        repeats_row = QHBoxLayout()
        repeats_label = label("Вариантов на набор", "section")
        self.repeats = count_field("Вариантов на набор")
        repeats_label.setBuddy(self.repeats)
        repeats_row.addWidget(repeats_label, 1)
        repeats_row.addWidget(self.repeats)
        left_layout.addLayout(repeats_row)
        right_layout.addWidget(label("Папка результатов", "section"))
        output_picker = QHBoxLayout()
        self.output = QLineEdit(str(output))
        self.output.setAccessibleName("Папка результатов")
        output_picker.addWidget(self.output, 1)
        self.output_picker = folder_picker(self, self.output)
        output_picker.addWidget(self.output_picker)
        right_layout.addLayout(output_picker)
        hint = label(output_hint, "hint")
        hint.setWordWrap(True)
        right_layout.addWidget(hint)
        layout.setStretch(0, 3)
        layout.addWidget(right, 2)


class ComposeWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Сборка портретов · Compose")
        self.resize(1420, 900)
        self.setMinimumSize(1120, 700)
        self.scratch: TemporaryDirectory | None = None
        self.job_dir: Path | None = None
        self.job_page: ModePage | None = None
        self.job_files: list[Path] = []
        self.job_count = 0
        self.started_at = 0.0
        self.last_image_at = 0.0
        self.processed_images = 0
        self.saved_images = 0
        self.saved_seconds = 0.0
        self.pending_log = ""
        self.stopped = False
        self.stdin = b""
        self.decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self.seed = uuid4().int % (2**31)
        try:
            self.categories = load_categories(CATEGORY_FILE)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Категории", str(exc))
            self.categories = BUILTIN_CATEGORIES.copy()

        self.process = QProcess(self)
        self.process.setWorkingDirectory(str(PROJECT))
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        env = QProcessEnvironment.systemEnvironment()
        env.insert("PYTHONIOENCODING", "utf-8")
        self.process.setProcessEnvironment(env)
        self.process.started.connect(self.write_input)
        self.process.readyReadStandardOutput.connect(self.read_log)
        self.process.finished.connect(self.finish)
        self.process.errorOccurred.connect(self.process_error)

        root = QWidget()
        root.setObjectName("window")
        self.setCentralWidget(root)
        layout = QVBoxLayout(root)
        layout.setContentsMargins(22, 18, 22, 16)
        layout.setSpacing(12)
        header = QHBoxLayout()
        heading = QVBoxLayout()
        heading.setSpacing(2)
        heading.addWidget(label("Сборка портретов", "title"))
        heading.addWidget(label("Примерка аксессуаров, перенос лица и портреты по референсам", "subtitle"))
        header.addLayout(heading, 1)
        model_row = QHBoxLayout()
        model_row.addWidget(label("Модель", "hint"))
        self.backend = QComboBox()
        for path in sorted(MODEL_DIR.glob("*.yaml"), key=lambda entry: (entry.stem != "minimax", entry.name)):
            try:
                profile = load_model_profile(path)
            except (OSError, ValueError) as exc:
                QMessageBox.warning(self, "Модели", str(exc))
                continue
            self.backend.addItem(profile.get("label") or path.stem, profile)
        self.backend.setMinimumWidth(178)
        model_row.addWidget(self.backend)
        header.addLayout(model_row)
        layout.addLayout(header)

        self.folders = FolderInputs(self.categories)
        self.files = FileInputs()
        self.accessory_inputs = AccessoryTransferInputs(self.categories)
        self.face_inputs = FaceTransferInputs()
        self.car_inputs = CarPortraitInputs()
        output_hint = "Каждый запуск сохраняет PNG в отдельной подпапке."
        self.folder_page = ModePage(self.folders, PROJECT / "compose_runs",
                                    "Каждый запуск создаёт подпапку с PNG и планом.")
        self.file_page = ModePage(self.files, PROJECT / "quick_compositions", output_hint)
        self.accessory_page = ModePage(
            self.accessory_inputs, PROJECT / "quick_compositions", output_hint, ACCESSORY_TRANSFER_PROMPT,
        )
        self.face_page = ModePage(
            self.face_inputs, PROJECT / "quick_compositions", output_hint, FACE_TRANSFER_PROMPT,
        )
        self.car_page = ModePage(
            self.car_inputs, PROJECT / "quick_compositions", output_hint, CAR_PORTRAIT_PROMPT,
        )
        self.pages = [self.folder_page, self.file_page, self.accessory_page, self.face_page, self.car_page]
        self.tabs = QTabWidget()
        self.tabs.addTab(self.folder_page, "Массовая генерация")
        self.tabs.addTab(self.file_page, "Одиночная генерация")
        self.tabs.addTab(self.accessory_page, "Перенос аксессуара")
        self.tabs.addTab(self.face_page, "Перенос лица")
        self.tabs.addTab(self.car_page, "Лицо в машине за стеклом")
        layout.addWidget(self.tabs, 1)

        footer = QHBoxLayout()
        self.summary = label("", "section")
        footer.addWidget(self.summary, 1)
        self.open_output = QPushButton("Открыть результаты")
        self.open_output.setEnabled(False)
        self.open_output.clicked.connect(self.open_results)
        footer.addWidget(self.open_output)
        self.stop = QPushButton("Остановить")
        self.stop.setEnabled(False)
        self.stop.clicked.connect(self.stop_process)
        footer.addWidget(self.stop)
        self.run_button = QPushButton("Сгенерировать")
        self.run_button.setObjectName("primary")
        self.run_button.clicked.connect(self.start_job)
        footer.addWidget(self.run_button)
        layout.addLayout(footer)

        log_header = QHBoxLayout()
        log_header.addWidget(label("Ход генерации", "section"), 1)
        self.status = label("Готово к запуску", "hint")
        log_header.addWidget(self.status)
        layout.addLayout(log_header)
        self.log = QPlainTextEdit()
        self.log.setObjectName("log")
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(400)
        self.log.setFixedHeight(104)
        layout.addWidget(self.log)
        self.tabs.currentChanged.connect(self.update_summary)
        self.preview_timer = QTimer(self)
        self.preview_timer.setSingleShot(True)
        self.preview_timer.setInterval(250)
        self.preview_timer.timeout.connect(self.update_prompt_preview)
        self.results_timer = QTimer(self)
        self.results_timer.setInterval(850)
        self.results_timer.timeout.connect(self.refresh_job_gallery)
        self.results_timer.timeout.connect(self.update_progress)
        self.tabs.currentChanged.connect(self.queue_prompt_preview)
        self.backend.currentIndexChanged.connect(self.queue_prompt_preview)
        for page in self.pages:
            page.inputs.changed.connect(self.update_summary)
            page.inputs.changed.connect(self.queue_prompt_preview)
            page.repeats.textChanged.connect(self.update_summary)
            page.gallery.current.clicked.connect(lambda checked=False, page=page: self.show_current(page))
            page.gallery.history.clicked.connect(lambda checked=False, page=page: self.open_history(page))
            page.prompt.textChanged.connect(self.queue_prompt_preview)
            page.use_accessory_prompt.toggled.connect(self.queue_prompt_preview)
        self.update_summary()

    def queue_prompt_preview(self) -> None:
        if self.tabs.currentWidget().use_accessory_prompt.isChecked():
            self.preview_timer.start()

    def request(self, page: ModePage, output: Path, repeats: int) -> dict:
        prompt = page.prompt.toPlainText().strip()
        if not prompt:
            raise ValueError("Укажи базовый промпт.")
        profile = self.backend.currentData()
        if profile is None:
            raise ValueError("Добавь профиль модели в configs/models.")
        data = {"prompt": prompt, "output": str(output), "repeats": repeats, "seed": self.seed,
                "backend": profile["backend"], "model_config": profile,
                "categories": self.categories}
        if page is self.folder_page:
            data["sources"] = self.folders.sources()
        elif page is self.file_page:
            portrait = self.files.portrait.text().strip()
            if not portrait:
                raise ValueError("Выбери якорный портрет.")
            if data["backend"] == "minimax" and self.files.count() > MINIMAX_REFERENCE_LIMIT:
                raise ValueError(f"MiniMax принимает до {MINIMAX_REFERENCE_LIMIT} файлов за запрос.")
            data.update(portrait=portrait, accessories=self.files.accessories())
        elif page is self.accessory_page:
            target = self.accessory_inputs.target.value()
            source = self.accessory_inputs.source.value()
            accessory_names = self.accessory_inputs.accessory_names()
            if not target:
                raise ValueError("Выбери целевое фото человека.")
            if not source:
                raise ValueError("Выбери исходное фото человека с аксессуаром.")
            if not accessory_names:
                raise ValueError("Выбери хотя бы один аксессуар.")
            data.update(task="accessory_transfer", target=target, source=source,
                        accessory_names=accessory_names)
        elif page is self.face_page:
            target = self.face_inputs.target.value()
            source_face = self.face_inputs.source.value()
            if not target:
                raise ValueError("Выбери целевое фото человека.")
            if not source_face:
                raise ValueError("Выбери исходное фото лица.")
            data.update(task="face_transfer", target=target, source_face=source_face)
        elif page is self.car_page:
            portrait = self.car_inputs.portrait.value()
            if not portrait:
                raise ValueError("Выбери фото лица.")
            data.update(task="car_portrait", portrait=portrait)
        else:
            raise ValueError("Неизвестная вкладка.")
        return data

    def update_prompt_preview(self) -> None:
        page = self.tabs.currentWidget()
        if not page.use_accessory_prompt.isChecked():
            return
        try:
            request = self.request(page, PROJECT, 1)
            text = preview_expression(request)
        except (OSError, RuntimeError, ValueError, csv.Error) as exc:
            text = str(exc)
        page.expression.setPlainText(text)

    def job_images(self) -> list[Path]:
        if self.job_files:
            return [path for path in self.job_files if path.is_file()]
        if self.job_dir is None:
            return []
        return sorted((self.job_dir / "images").glob("*.png"))

    def refresh_job_gallery(self) -> None:
        if self.job_page is not None:
            page = self.job_page
            page.current_images = self.job_images()
            if not page.gallery.browsing_history:
                page.gallery.add_images(page.current_images)

    def show_current(self, page: ModePage, message: str = "") -> None:
        page.gallery.show_run(page.current_images, message or "Здесь появятся изображения текущей генерации")

    def open_history(self, target: ModePage) -> None:
        runs: dict[Path, list[Path]] = {}
        seen_directories: set[Path] = set()
        for page in self.pages:
            if not (output := page.output.text().strip()):
                continue
            directory = Path(output).expanduser().resolve()
            if directory in seen_directories:
                continue
            seen_directories.add(directory)
            for folder in directory.glob("compose_*"):
                if folder == self.job_dir or not folder.is_dir():
                    continue
                paths = sorted((folder / "images").glob("*.png")) or sorted(folder.glob("*.png"))
                if paths:
                    runs[folder] = paths
            legacy: dict[Path, list[Path]] = {}
            for path in sorted(directory.glob("compose_*.png")):
                stem = re.sub(r"^(compose_\d{8}_\d{6}_[0-9a-f]{8})_\d{3,}$", r"\1", path.stem)
                legacy.setdefault(directory / stem, []).append(path)
            runs.update(legacy)
        if not runs:
            QMessageBox.information(self, "Предыдущие генерации", "В выбранных папках ещё нет предыдущих результатов.")
            return
        choices = {str(path): path for path in sorted(runs, key=lambda path: path.name, reverse=True)}
        selected, ok = QInputDialog.getItem(self, "Предыдущие генерации", "Выбери папку запуска", list(choices), 0, False)
        if ok:
            run = choices[selected]
            target.gallery.show_run(runs[run], "", history_name=run.name)

    def update_summary(self) -> None:
        page = self.tabs.currentWidget()
        repeats = count_value(page.repeats)
        if not repeats:
            text = "Укажи число вариантов"
        elif page is self.folder_page:
            combinations = self.folders.total()
            text = f"Комбинаций  {combinations:,}  ·  PNG  {combinations * repeats:,}"
            if not self.folders.ready():
                text = "Выбери папки и укажи количество"
        elif page is self.file_page:
            text = f"Итоговых PNG  {repeats:,}" if self.files.portrait.text() else "Выбери якорный портрет"
        elif page is self.accessory_page:
            text = (f"Итоговых PNG  {repeats:,}" if self.accessory_inputs.ready()
                    else "Выбери два фото и хотя бы один аксессуар")
        elif page is self.face_page:
            text = f"Итоговых PNG  {repeats:,}" if self.face_inputs.ready() else "Выбери два фото"
        else:
            text = f"Итоговых PNG  {repeats:,}" if self.car_inputs.ready() else "Выбери фото лица"
        self.summary.setText(text.replace(",", " "))

    def start_job(self) -> None:
        try:
            self.prepare_job()
        except (OSError, ValueError) as exc:
            self.cleanup_scratch()
            QMessageBox.warning(self, "Проверь параметры", str(exc))

    def prepare_job(self) -> None:
        page = self.tabs.currentWidget()
        output = page.output.text().strip()
        if not output:
            raise ValueError("Укажи папку результатов.")
        repeats = count_value(page.repeats)
        if not repeats:
            raise ValueError("Укажи положительное число вариантов на набор.")
        output_dir = Path(output).expanduser().resolve()
        stamp = f"{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
        job_dir = output_dir / f"compose_{stamp}"
        if page is self.folder_page:
            job_files = []
            request = self.request(page, job_dir, repeats)
            count = prod(source["count"] for source in request["sources"]) * repeats
        else:
            target = job_dir / f"compose_{stamp}.png"
            request = self.request(page, target, repeats)
            job_dir.mkdir(parents=True, exist_ok=False)
            self.scratch = TemporaryDirectory(prefix=".compose_", dir=job_dir)
            request["scratch"] = self.scratch.name
            job_files = variant_paths(target, repeats)
            count = repeats

        self.stdin = json.dumps(request, ensure_ascii=False).encode("utf-8")
        self.job_dir, self.job_files, self.job_count = job_dir, job_files, count
        self.job_page = page
        page.current_images = []
        self.show_current(page, "Генерация выполняется")
        self.stopped = False
        self.decoder.reset()
        self.pending_log = ""
        self.started_at = self.last_image_at = monotonic()
        self.processed_images = 0
        self.saved_images = 0
        self.saved_seconds = 0.0
        self.log.clear()
        self.update_progress()
        self.set_busy(True)
        self.results_timer.start()
        self.process.start(sys.executable, ["-B", "-u", str(PROJECT / "compose_v2_worker.py")])

    def write_input(self) -> None:
        if self.stdin:
            self.process.write(self.stdin)
        self.process.closeWriteChannel()

    def set_busy(self, state: bool) -> None:
        for page in self.pages:
            for control in (page.inputs, page.repeats, page.output, page.output_picker):
                control.setEnabled(not state)
        self.backend.setEnabled(not state)
        self.run_button.setEnabled(not state)
        self.stop.setEnabled(state)
        self.open_output.setEnabled(bool(self.job_dir and self.job_dir.is_dir()) and not state)

    def read_log(self) -> None:
        self.read_worker_text(self.decoder.decode(bytes(self.process.readAllStandardOutput())))

    def read_worker_text(self, text: str, *, final: bool = False) -> None:
        *lines, self.pending_log = (self.pending_log + text).split("\n")
        if final and self.pending_log:
            lines.append(self.pending_log)
            self.pending_log = ""
        for line in lines:
            match = IMAGE_TIMING.fullmatch(line.rstrip("\r"))
            if match:
                index, count, item, outcome, duration = match.groups()
                self.processed_images = int(index)
                if outcome == "saved":
                    self.saved_images += 1
                    self.saved_seconds += float(duration)
                self.last_image_at = monotonic()
                action = "сохранено" if outcome == "saved" else "ошибка"
                line = f"[{index}/{count}] {item} · {action} за {duration} с"
            self.append_log(line + "\n")
        if lines and not final:
            self.update_progress()

    def elapsed_text(self, now: float) -> str:
        return str(timedelta(seconds=int(max(0, now - self.started_at))))

    def update_progress(self) -> None:
        now = monotonic()
        if self.saved_images:
            average = self.saved_seconds / self.saved_images
            remaining = max(0, (self.job_count - self.processed_images) * average - (now - self.last_image_at))
            eta = f"~{timedelta(seconds=round(remaining))}"
        else:
            eta = "оценивается…"
        self.status.setText(f"Обработано {self.processed_images} из {self.job_count}"
                            f" · прошло {self.elapsed_text(now)} · осталось {eta}")

    def append_log(self, text: str) -> None:
        if text:
            self.log.moveCursor(QTextCursor.MoveOperation.End)
            self.log.insertPlainText(text)
            self.log.ensureCursorVisible()

    def finish(self, exit_code: int, exit_status: QProcess.ExitStatus) -> None:
        self.results_timer.stop()
        self.read_log()
        self.read_worker_text(self.decoder.decode(b"", final=True), final=True)
        try:
            count = self.saved_count()
        except (OSError, KeyError) as exc:
            self.append_log(f"\nНе удалось прочитать результаты. {exc}\n")
            count = 0
        if self.stopped:
            text = "Остановлено"
        elif exit_code == 0 and exit_status == QProcess.ExitStatus.NormalExit and count == self.job_count:
            text = "Готово"
        else:
            text = "Есть ошибки"
        summary = f"{text} · сохранено {count} из {self.job_count} · всего {self.elapsed_text(monotonic())}"
        self.status.setText(summary)
        self.append_log(f"\n{summary}\n")
        self.refresh_job_gallery()
        if not count and self.job_page is not None and not self.job_page.gallery.browsing_history:
            self.show_current(self.job_page, text)
        self.cleanup_scratch()
        self.set_busy(False)
        self.seed = uuid4().int % (2**31)
        self.queue_prompt_preview()

    def saved_count(self) -> int:
        if self.job_files:
            return sum(path.is_file() for path in self.job_files)
        if self.job_dir is None:
            return 0
        manifest = self.job_dir / "metadata.csv"
        if not manifest.is_file():
            return 0
        with manifest.open(encoding="utf-8-sig", newline="") as file:
            return sum((self.job_dir / row["file_name"]).is_file() for row in csv.DictReader(file))

    def process_error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self.results_timer.stop()
            self.append_log(self.process.errorString())
            self.status.setText("Не удалось запустить генератор")
            if self.job_page is not None and not self.job_page.gallery.browsing_history:
                self.show_current(self.job_page, "Не удалось запустить генератор")
            self.cleanup_scratch()
            self.set_busy(False)

    def cleanup_scratch(self) -> None:
        if self.scratch is not None:
            try:
                self.scratch.cleanup()
            except OSError as exc:
                self.append_log(f"\nНе удалось удалить временную папку. {exc}\n")
            self.scratch = None

    def open_results(self) -> None:
        if self.job_dir is not None:
            images = self.job_dir / "images"
            directory = images if not self.job_files and images.is_dir() else self.job_dir
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(directory)))

    def stop_process(self) -> None:
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.stopped = True
            self.process.kill()

    def closeEvent(self, event: QCloseEvent) -> None:
        unsaved = next((row for row in self.folders.rows if row.dirty), None)
        if unsaved is not None and not unsaved.can_discard():
            event.ignore()
            return
        if self.process.state() != QProcess.ProcessState.NotRunning:
            self.stop_process()
            self.process.waitForFinished(3000)
        event.accept()

    def resizeEvent(self, event: QResizeEvent) -> None:
        super().resizeEvent(event)
        if hasattr(self, "log"):
            log_height = 64 if event.size().height() < 740 else 104
            if self.log.height() != log_height:
                self.log.setFixedHeight(log_height)


def configure_app(app: QApplication) -> None:
    app.setStyle("Fusion")
    if sys.platform == "win32" and "Segoe UI" not in QFontDatabase.families():
        # A restricted desktop can allow reading font files but hide system font registration.
        font_dir = Path(os.environ.get("SystemRoot", "C:/Windows")) / "Fonts"
        for filename in ("segoeui.ttf", "segoeuib.ttf"):
            try:
                data = (font_dir / filename).read_bytes()
            except OSError:
                continue
            QFontDatabase.addApplicationFontFromData(QByteArray(data))
    font = app.font()
    if "Segoe UI" in QFontDatabase.families():
        font = QFont("Segoe UI")
    font.setPointSize(10)
    app.setFont(font)
    app.setStyleSheet(STYLESHEET)


def main() -> None:
    app = QApplication(sys.argv)
    configure_app(app)
    window = ComposeWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
