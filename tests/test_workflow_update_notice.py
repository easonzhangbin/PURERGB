"""Startup update checks must not block or act on a closed window."""

import threading

import pytest
from PyQt6 import sip
from PyQt6.QtCore import QUrl
from PyQt6.QtTest import QTest
from PyQt6.QtWidgets import QApplication, QVBoxLayout, QWidget

from pure_rgb import release, workflow_update_notice


@pytest.fixture
def notice(gui_application_lifetime):
    app = QApplication.instance()
    owner = QWidget()
    layout = QVBoxLayout(owner)
    item = workflow_update_notice.UpdateNotice(owner)
    layout.addWidget(item)
    owner.show()
    app.processEvents()
    yield item
    if not sip.isdeleted(item):
        item.dispose()
    if not sip.isdeleted(owner):
        sip.delete(owner)
    app.processEvents()


def wait_until(predicate):
    for _ in range(100):
        if predicate():
            return
        QTest.qWait(10)
    assert predicate()


def test_installed_update_shows_changes_and_opens_that_release(notice, monkeypatch):
    visited = []
    monkeypatch.setattr(workflow_update_notice.QDesktopServices, "openUrl",
                        lambda url: visited.append(url) or True)
    notice.show_installed_release()
    assert notice.isVisible()
    assert f"已更新到 PURE RGB {release.APP_VERSION}" in notice.message.text()
    assert "已校验的线性缓存" in notice.message.text() and "100% 原像素" in notice.message.text()
    assert "生成新的完整成片" in notice.message.text() and "原始 RAW 接回原位置" in notice.message.text()
    assert notice.open_button.text() == "查看更新说明"
    notice.open_button.click()
    assert visited == [QUrl(f"{release.RELEASES_URL}/tag/v{release.APP_VERSION}")]
    notice.dismiss_button.click()
    assert not notice.isVisible()


def test_new_version_is_checked_asynchronously_and_opens_official_page(notice, monkeypatch):
    started = threading.Event()
    release_worker = threading.Event()

    def check():
        started.set()
        assert release_worker.wait(3)
        return "0.1.2"

    visited = []
    monkeypatch.setattr(release, "check_newer_release", check)
    monkeypatch.setattr(workflow_update_notice.QDesktopServices, "openUrl",
                        lambda url: visited.append(url) or True)
    notice.schedule()
    assert notice._startup.isActive() and notice._timer.interval() == 24 * 60 * 60 * 1000
    notice.check()
    assert started.wait(1)
    assert notice._checking and not notice.isVisible()
    # The main event loop can process a timer while the network task is blocked.
    ticked = []
    workflow_update_notice.QTimer.singleShot(0, lambda: ticked.append(True))
    wait_until(lambda: bool(ticked))
    release_worker.set()
    wait_until(lambda: not notice._checking)
    assert notice.isVisible() and "0.1.2" in notice.message.text()
    notice.open_button.click()
    assert visited == [QUrl(release.RELEASES_URL)]
    notice.dismiss_button.click()
    assert not notice.isVisible()


@pytest.mark.parametrize("outcome", [None, OSError("offline")])
def test_no_update_and_offline_are_silent(notice, monkeypatch, outcome):
    def check():
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(release, "check_newer_release", check)
    notice.check()
    wait_until(lambda: not notice._checking)
    assert not notice.isVisible()


def test_close_during_network_check_never_waits_or_displays_notice(notice, monkeypatch):
    started, release_worker, finished = threading.Event(), threading.Event(), threading.Event()

    def check():
        started.set()
        release_worker.wait(3)
        finished.set()
        return "0.1.2"

    monkeypatch.setattr(release, "check_newer_release", check)
    notice.check()
    assert started.wait(1)
    notice.dispose()
    assert not notice.isVisible() and not notice._timer.isActive()
    sip.delete(notice)
    release_worker.set()
    assert finished.wait(1)
    QTest.qWait(20)
