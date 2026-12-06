"""Use one QApplication for the test process, as the desktop entry does.

Module-scoped GUI fixtures otherwise repeatedly destroy QApplication while
PyQt still holds native-window wrappers.  On Cocoa this can fault in SIP's
cleanup_qobject between modules, outside any test or application callback.
"""

import sys

import pytest


@pytest.fixture(scope="session", autouse=True)
def gui_application_lifetime():
    # Qt-free numerical test runs do not need a platform integration.  GUI test
    # collection imports QtWidgets before fixture setup; reuse it if present.
    if "PyQt6.QtWidgets" not in sys.modules:
        yield None
        return
    from pure_rgb.preview_ui import prepare_plugins
    from PyQt6.QtWidgets import QApplication

    prepare_plugins()
    application = QApplication.instance() or QApplication([])
    application.setQuitOnLastWindowClosed(False)
    yield application
