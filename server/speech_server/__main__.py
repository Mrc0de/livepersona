"""python -m speech_server   (env: SPEECH_HOST, SPEECH_PORT, SPEECH_STT_MODEL, SPEECH_DEVICE, SPEECH_COMPUTE_TYPE, SPEECH_TTS_LANG)"""

import logging
import os

import uvicorn

from .app import create_app

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    uvicorn.run(create_app(), host=os.environ.get("SPEECH_HOST", "127.0.0.1"),
                port=int(os.environ.get("SPEECH_PORT", "8810")), log_level="info")
