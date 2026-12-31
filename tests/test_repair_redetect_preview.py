"""Review output must follow the edited preview, not the signed detector base."""

import json

import pytest

from pure_rgb import repair_bridge as bridge


@pytest.fixture
def transaction(tmp_path, monkeypatch):
    file = tmp_path / "receipt.json"
    initial = dict(state="previewed", revision="original", backend=dict(root="neg", fingerprint="abc"),
                   work_root="work", review_path="review-1", review=dict(depth=16),
                   source=dict(path="input.tiff"), edits=dict(excludedRegions=[], strokes=[]))
    file.write_text(json.dumps(initial))
    monkeypatch.setattr(bridge, "backend_identity", lambda root: initial["backend"])
    monkeypatch.setattr(bridge, "_bind_source", lambda source: "bound")

    def verify(source, cleaned, mask, *, source_identity):
        assert source == initial["source"] and source_identity == "bound"
        return dict(path=cleaned, mask_path=mask)

    monkeypatch.setattr(bridge, "verify_repair", verify)
    calls = []
    rendered = dict(cleanedPath="edited.tiff", maskPath="edited-mask.tiff", protectedRegions=[2])
    detected = dict(reviewPath="review-2", review=dict(depth=16, cleanedPath="base.tiff", maskPath="base-mask.tiff"))

    def run(root, work, command, flags, progress):
        calls.append((command, flags))
        if command == "redetect":
            return detected
        if command == "confirm":
            return dict(paths=dict(cleaned="published.tiff", mask="published-mask.tiff"), protectedRegions=[2])
        return rendered

    monkeypatch.setattr(bridge, "run_cli", run)
    return file, dict(receipt=str(file), revision="original"), calls, detected, rendered


def test_redetect_uses_remapped_preview_and_keeps_rebate_until_confirmation(transaction):
    file, request, calls, detected, rendered = transaction
    stroke = dict(kind="add", radius=3, points=[[50, 71]])
    detected.update(preview=rendered, excludedRegions=[3])
    receipt = bridge.redetect(dict(request, edits=dict(excludedRegions=[7], strokes=[stroke]), keep_rebate=True), None)
    assert receipt["preview"] == dict(path="edited.tiff", mask_path="edited-mask.tiff")
    assert receipt["review"]["maskPath"] == "base-mask.tiff"
    assert receipt["edits"] == dict(excludedRegions=[3], strokes=[stroke])
    assert receipt["protected_regions"] == [2]
    for confirm in (False, True):
        next_receipt = bridge.revise(dict(request, output="output"), None, confirm=confirm)
        assert next_receipt["protected_regions"] == [2]
        assert next_receipt["keep_rebate"] is True
        assert json.loads(calls[-1][1]["edits"].read_text()) == receipt["edits"]
        assert calls[-1][1]["review"] == "review-2"
    assert [cmd for cmd, _ in calls] == ["redetect", "preview", "confirm"]
    assert all(flags["keep-rebate"] == "yes" for _, flags in calls)
    assert json.loads(file.read_text())["state"] == "confirmed"


def test_legacy_unedited_result_uses_base_without_new_cli_flags(transaction):
    _, request, calls, _, _ = transaction
    receipt = bridge.redetect(request, None)
    assert receipt["preview"] == dict(path="base.tiff", mask_path="base-mask.tiff")
    assert not receipt["keep_rebate"] and receipt["protected_regions"] == []
    assert set(calls[0][1]) == {"review", "edits", "dust-sensitivity", "fiber-sensitivity", "scratch-sensitivity"}


def test_preview_only_rebate_change_overrides_older_detection_choice(transaction):
    file, request, calls, _, rendered = transaction
    receipt = json.loads(file.read_text())
    receipt["redetection"] = dict(keep_rebate=True)
    file.write_text(json.dumps(receipt))
    assert bridge.revise(request, None)["protected_regions"] == [2]
    rendered["protectedRegions"] = []
    assert not bridge.revise(dict(request, keep_rebate=False), None)["protected_regions"]
    assert not bridge.revise(request, None)["keep_rebate"]
    assert [(cmd, flags.get("keep-rebate")) for cmd, flags in calls] == [
        ("preview", "yes"), ("preview", None), ("preview", None)
    ]


def test_missing_edited_result_or_interruption_preserves_review(transaction, monkeypatch):
    file, request, _, _, _ = transaction
    original = file.read_bytes()
    with pytest.raises(ValueError, match="预览"):
        bridge.redetect(dict(request, keep_rebate=True), None)
    assert file.read_bytes() == original

    def cancel(*args):
        assert file.read_bytes() == original
        raise InterruptedError

    monkeypatch.setattr(bridge, "run_cli", cancel)
    with pytest.raises(InterruptedError):
        bridge.redetect(request, None)
    assert file.read_bytes() == original
