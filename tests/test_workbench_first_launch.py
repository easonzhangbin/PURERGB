"""Run the normal first launch in its own Qt process and open the bundled manual."""

import os
from pathlib import Path
import subprocess
import sys


REPO = Path(__file__).resolve().parents[1]


def test_first_launch_opens_workbench_and_manual_is_available(tmp_path):
    from pure_rgb import VENDOR_ROOT

    env = dict(os.environ)
    env.update(
        PURE_RGB_TEST_WORKSPACE=str(tmp_path),
        PURE_RGB_BUNDLED_VENDOR=str(VENDOR_ROOT),
        NEGPY_USER_DIR=str(tmp_path / "negpy"),
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=os.pathsep.join((str(REPO), env.get("PYTHONPATH", ""))),
    )
    subprocess.run([sys.executable, __file__], cwd=REPO, env=env, check=True, timeout=40)
    assert (tmp_path / "outputs/workflow-ui-state/preferences.json").is_file()
    assert not (tmp_path / "outputs/workflow-ui-state/introduction.json").exists()


def check_first_launch():
    from PyQt6.QtCore import QTimer
    from PyQt6.QtWidgets import QApplication, QDialog, QTextBrowser

    from pure_rgb import workflow_desktop as desktop

    show = desktop.WorkflowWindow.showMaximized
    errors = []

    def start(window):
        show(window)

        def verify():
            try:
                assert window.isVisible()
                assert not any(isinstance(widget, QDialog) and widget.isVisible()
                               for widget in QApplication.topLevelWidgets())
                actions = {action.text(): action for action in window.application_menu.actions()}
                assert not any("首次使用" in title for title in actions)
                actions["使用指南"].trigger()
                manual = window.settings_window._manual_dialog
                assert manual.isVisible() and "使用指南" in manual.windowTitle()
                assert "PURE RGB" in manual.findChild(QTextBrowser).toPlainText()
                manual.close()
            except Exception as error:
                errors.append(error)
            finally:
                QApplication.quit()

        # Exercise normal launch past the former delayed introduction.
        QTimer.singleShot(1250, verify)

    desktop.WorkflowWindow.showMaximized = start
    assert desktop.main() == 0
    if errors:
        raise errors[0]


if __name__ == "__main__":
    check_first_launch()
