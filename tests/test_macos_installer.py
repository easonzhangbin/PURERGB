"""A successful launch by the builder does not prove a root-owned install works."""

from pathlib import Path
import runpy
import stat

import pytest


installer = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tools/build_macos_installer.py"))


def test_staged_bundle_access(tmp_path):
    root = tmp_path / "root"
    app = root / "PURE RGB.app"
    app.mkdir(parents=True, mode=0o700)
    module, launcher = app / "preview_ui.py", app / "PURE RGB"
    for path, mode in ((module, 0o600), (launcher, 0o700)):
        path.write_text("test")
        path.chmod(mode)
    outside = tmp_path / "unrelated"
    outside.touch(mode=0o600)
    (app / "link").symlink_to(outside)
    installer["prepare_permissions"](root)
    assert stat.S_IMODE(module.stat().st_mode) == 0o644
    assert stat.S_IMODE(launcher.stat().st_mode) == 0o755
    assert stat.S_IMODE(app.stat().st_mode) == 0o755
    assert stat.S_IMODE(outside.stat().st_mode) == 0o600


@pytest.mark.parametrize("mode", ["100600", "40700", "100744", "100640"])
def test_installer_rejects_inaccessible_payload(mode):
    row = f"./PURE RGB.app/Contents/Resources/Source/pure_rgb/preview_ui.py\t{mode}"
    with pytest.raises(ValueError, match="preview_ui.py"):
        installer["check_permissions"](row)


def test_installer_allows_readable_resources_and_executables():
    installer["check_permissions"](".\t40755\n./PURE RGB.app/a.py\t100644\n./PURE RGB.app/tool\t100755\n")
