"""Identify saved Native prints affected by the measured-highlight matte update."""

METERED_HIGHLIGHT_RENDER_POLICY = "continuous-source-matte-v2"


def uses_metered_highlight_matte(recipe):
    if not recipe.get("metered_highlight_area"):
        return False
    from .native_headroom import metered_headroom, native_headroom_active

    return native_headroom_active(recipe) and metered_headroom(recipe)[0] is not None


def saved_metered_highlight_current(manifest):
    return manifest.get("metered_highlight_render_policy") == METERED_HIGHLIGHT_RENDER_POLICY


def highlight_evidence_fields(processing):
    # Build 79 recorded the display rectangles alone. Keep its metering window,
    # but let an explicit review reconstruct the matte from the original source.
    evidence = processing.get("highlight_evidence")
    return {"highlight_evidence": evidence} if isinstance(evidence, dict) and "matte" in evidence else {}
