"""Synthetic UI projects and canvas events for smart metering tests."""

from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtGui import QColor, QImage, QMouseEvent
from PyQt6.QtWidgets import QApplication

from pure_rgb.workflow_ui_model import RESULT_MODES
from pure_rgb.workspace import write_json


def add_photo(project, directory, name, *, bw=False):
    """Save a synthetic render identity so UI-only tests can edit the photo."""
    paths = []
    for channel in ("mono",) if bw else "RGB":
        path = directory / f"{name}_{channel}.RW2"
        path.write_bytes(f"Synthetic identity for {name} {channel}".encode())
        paths.append(str(path))
    project.add_photo(paths, "bw" if bw else "rgb")
    job = project.enqueue()
    directory = project.workspace.root / "runs" / job["id"]
    record = dict(
        path=str(directory / "native.tiff"),
        sha256="a" * 64,
        shape=[600, 800, 3],
        icc_sha256="b" * 64,
    )
    write_json(
        directory / "manifest.json",
        dict(
            state="complete",
            recipe=job["recipe"],
            inputs=job["inputs"],
            roi=job["recipe"].get("roi") or [0, 0, 800, 600],
            source_shape=[600, 800, 3],
            results={"native": record, RESULT_MODES[project.photo()["engine"]]: record},
        ),
    )
    project.completed(job["id"])
    return project.photo()


def ready_photo(window, directory):
    photo = add_photo(window.project, directory, "capture")
    window.set_stage(3)
    return photo


def positive_frame(window, directory):
    ready_photo(window, directory)
    window.set_stage(2)
    recipe = window.project.recipe()
    recipe["output_orientation"] = dict(
        version=1, quarter_turns=1, flip_horizontal=True, flip_vertical=False
    )
    window.project.set_recipe(recipe)
    image = QImage(250, 300, QImage.Format.Format_RGB32)
    image.fill(QColor("#c53024"))
    image.setPixelColor(0, 0, QColor("#275dc5"))
    window.canvas.set_images(image, image, "NegPy · 原生")
    window.shown_context = window.preview_context()


def viewport_point(view, source):
    point = view.mapping.source_to_preview(
        source, (view.pixmap.width(), view.pixmap.height())
    )
    return view.viewportTransform().map(QPointF(*point))


def send_mouse(
    view,
    kind,
    position,
    button=Qt.MouseButton.NoButton,
    buttons=Qt.MouseButton.NoButton,
):
    viewport = view.viewport()
    position = QPointF(position)
    event = QMouseEvent(
        kind,
        position,
        QPointF(viewport.mapToGlobal(position.toPoint())),
        button,
        buttons,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(viewport, event)
