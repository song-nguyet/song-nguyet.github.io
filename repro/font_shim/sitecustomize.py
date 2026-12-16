"""Cosmetic display-font fallback for the released JKO telemetry scripts.

The released v5.0.0 scripts hard-code Android's ``/system/fonts/DroidSans-Bold.ttf``
when rendering a telemetry PNG, *after* the JSON metrics and checkpoint have
been written. On Linux/macOS/Windows hosts that font is absent, so the render
step raises ``OSError: cannot open resource`` and the script exits non-zero.

This module is loaded automatically by Python's ``site`` machinery because the
hub harness puts this directory first on ``PYTHONPATH``. It remaps only missing
``/system/fonts/...`` paths to a locally available bold font. It does not touch
the pinned source bytes, the training code, the metrics, or the checkpoint.
"""

from __future__ import annotations

import os

_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    "/usr/share/fonts/truetype/freefont/FreeSansBold.ttf",
    "/usr/share/fonts/TTF/DejaVuSans-Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
)


def _install(candidates: tuple[str, ...] = _CANDIDATES) -> bool:
    """Wrap ``PIL.ImageFont.truetype`` when a fallback font is available."""
    fallback = next((path for path in candidates if os.path.exists(path)), None)
    if fallback is None:
        return False
    try:
        from PIL import ImageFont
    except Exception:
        return False

    original = ImageFont.truetype
    if getattr(original, "_neuralese_font_shim", False):
        return True

    def truetype(font=None, size=10, *args, **kwargs):
        if (
            isinstance(font, str)
            and font.startswith("/system/fonts/")
            and not os.path.exists(font)
        ):
            font = fallback
        return original(font, size, *args, **kwargs)

    truetype._neuralese_font_shim = True  # type: ignore[attr-defined]
    ImageFont.truetype = truetype
    return True


if __name__ == "__main__":  # pragma: no cover - manual diagnostic
    print("font shim active:", _install())
else:
    _install()
