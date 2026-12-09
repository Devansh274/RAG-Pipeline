import sys

from dotenv import load_dotenv
load_dotenv()

from .logging_setup import get_logger, setup_logging
from .validation import validate_config
from .pipeline import run

logger = get_logger("main")


def main():
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    log_path = setup_logging()
    logger.info("Log file", log_file=str(log_path) if log_path else None)
    try:
        validate_config()
        run()
    except KeyboardInterrupt:
        logger.warning("Interrupted. Embeddings already saved to Chroma are kept; re-run to resume.")
        return 130
    except Exception:
        logger.exception("Run failed")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
