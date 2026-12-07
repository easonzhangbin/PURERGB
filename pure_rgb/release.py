"""Public PURE RGB release metadata and stable release comparison."""

import re
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.parse import urlsplit
from urllib.request import Request, urlopen


APP_VERSION = "0.2.11"
GITHUB_REPOSITORY = "easonzhangbin/PURERGB"
GITHUB_URL = f"https://github.com/{GITHUB_REPOSITORY}"
RELEASES_URL = f"{GITHUB_URL}/releases"
LATEST_RELEASE_URL = f"{RELEASES_URL}/latest"
OPERATING_MANUAL_PATH = "docs/OPERATING_MANUAL.zh-CN.md"
OPERATING_MANUAL_URL = f"{GITHUB_URL}/blob/v{APP_VERSION}/{OPERATING_MANUAL_PATH}"
DONATION_URL = f"{GITHUB_URL}/blob/main/SUPPORT.md"

_VERSION = re.compile(r"v?(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})\.(0|[1-9][0-9]{0,8})")


def _build_info():
    try:
        info = json.loads(Path(__file__).with_name("build-info.json").read_text())
    except (OSError, ValueError, TypeError):
        return {}
    return info if isinstance(info, dict) else {}


def is_stable_package():
    return _build_info().get("test") is False


def version_description():
    """Identify a local test build without changing stable update comparison."""
    info = _build_info()
    if info.get("test") is True:
        build = info.get("build")
        if isinstance(build, str) and re.fullmatch(r"[1-9][0-9]*", build):
            return f"{APP_VERSION} 测试版 · Build {build}"
    return APP_VERSION


def check_newer_release():
    """Resolve GitHub's latest stable release link and compare its tag."""
    request = Request(
        LATEST_RELEASE_URL, method="HEAD", headers={"User-Agent": f"PURE-RGB/{APP_VERSION}"},
    )
    try:
        with urlopen(request, timeout=8) as response:
            target = urlsplit(response.geturl())
    except HTTPError as error:
        if error.code == 404:
            raise ValueError("GitHub 暂无可查询的正式发布。") from error
        raise ValueError("暂时无法检查更新。") from error
    except OSError as error:
        raise ValueError("暂时无法检查更新。") from error
    prefix = f"/{GITHUB_REPOSITORY}/releases/tag/"
    if target.scheme != "https" or target.netloc != "github.com" or not target.path.startswith(prefix):
        raise ValueError("无法识别 GitHub 返回的版本。")
    match = _VERSION.fullmatch(target.path.removeprefix(prefix))
    if match is None:
        raise ValueError("无法识别 GitHub 返回的版本。")
    latest = tuple(map(int, match.groups()))
    current = tuple(map(int, APP_VERSION.split(".")))
    return ".".join(match.groups()) if latest > current else None
