"""Third-party web assets, fetched on demand rather than vendored in the repo.

three.js is 660 kB of somebody else's minified code.  Keeping a copy in git makes
every clone heavy and every diff of ``web/`` noisy, so ``web/`` holds only our own
files and the build drops the library in on first use, byte-verified.

    PYTHONPATH=. .venv/bin/python -m microbot_rl.deps
"""

from __future__ import annotations

import hashlib
import pathlib
import urllib.request

WEB = pathlib.Path(__file__).resolve().parent / "web"

THREE_VERSION = "0.160.0"
THREE_FILE = "three.module.min.js"
THREE_SHA256 = "3e690ac7d180b0aadf0891bea39eec643e29e2d3e75c99b18689518665f69ba6"
THREE_URLS = (
    f"https://unpkg.com/three@{THREE_VERSION}/build/three.module.min.js",
    f"https://cdn.jsdelivr.net/npm/three@{THREE_VERSION}/build/three.module.min.js",
)


def ensure_three(dest: pathlib.Path | str | None = None) -> pathlib.Path:
    """Return a verified three.js build, downloading it if this checkout has none."""
    path = pathlib.Path(dest) if dest else WEB / THREE_FILE
    if path.exists():
        return path

    problems = []
    for url in THREE_URLS:
        try:
            with urllib.request.urlopen(url, timeout=30) as response:
                data = response.read()
        except Exception as exc:  # noqa: BLE001 - try the next mirror
            problems.append(f"{url}: {exc}")
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest != THREE_SHA256:
            problems.append(f"{url}: sha256 {digest}, expected {THREE_SHA256}")
            continue
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return path

    raise RuntimeError(
        f"cannot provide {THREE_FILE} (three.js {THREE_VERSION}). "
        f"Download it once by hand into {path.parent}:\n  "
        + "\n  ".join(problems)
    )


if __name__ == "__main__":
    print(ensure_three())
