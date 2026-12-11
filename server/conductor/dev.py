"""Local development launcher: mock brain + mock face on http://localhost:8800, token "dev".

    python -m conductor.dev

Any LIVEPERSONA_* variable you set still wins (e.g. LIVEPERSONA_BRAIN=wav LIVEPERSONA_WAV=hello.wav,
or LIVEPERSONA_BRAIN=minicpm with tests/fake_minicpm.py running).
"""

from __future__ import annotations

import os

DEFAULTS = {
    "LIVEPERSONA_TOKEN": "dev",
    "LIVEPERSONA_BRAIN": "mock",
    "LIVEPERSONA_FACE": "mock",
    "LIVEPERSONA_HOST": "127.0.0.1",
    "LIVEPERSONA_PORT": "8800",
}

if __name__ == "__main__":
    for key, value in DEFAULTS.items():
        os.environ.setdefault(key, value)
    from .__main__ import main

    main()
