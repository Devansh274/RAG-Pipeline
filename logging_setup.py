import logging
import sys
from datetime import datetime

from config import LOG_LEVEL, LOG_TO_FILE, LOG_DIR


def setup_logging():
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)          
    root.handlers.clear()                 

    console = logging.StreamHandler(sys.stdout)
    console.setLevel(LOG_LEVEL)
    console.setFormatter(logging.Formatter("%(levelname)-8s %(message)s"))
    root.addHandler(console)

    log_path = None
    if LOG_TO_FILE:
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOG_DIR / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"
        fh = logging.FileHandler(log_path, encoding="utf-8")   
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S"))
        root.addHandler(fh)

    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "hnswlib",
                  "voyageai", "anthropic", "google", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_path