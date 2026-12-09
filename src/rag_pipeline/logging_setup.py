import logging
import sys
from datetime import datetime
from .config import settings

try:
    import structlog
except ImportError:
    structlog = None

try:
    from rich.console import Console
    from rich.logging import RichHandler
except ImportError:
    Console = None
    RichHandler = None


def bind_context(**context):
    if structlog is not None:
        structlog.contextvars.bind_contextvars(**context)


def clear_context():
    if structlog is not None:
        structlog.contextvars.clear_contextvars()


def get_logger(name: str = __name__):
    if structlog is not None:
        return structlog.stdlib.get_logger(name)

    logger = logging.getLogger(name)

    class _FallbackLogger:
        def __getattr__(self, method_name):
            method = getattr(logger, method_name)

            def log(message, *args, **kwargs):
                if kwargs:
                    message = f"{message} " + " ".join(
                        f"{key}={value}" for key, value in kwargs.items()
                    )
                return method(message, *args)

            return log

    return _FallbackLogger()


def setup_logging():
    root = logging.getLogger()
    root.setLevel(logging.DEBUG)
    root.handlers.clear()

    log_path = None
    if settings.log_to_file:
        settings.log_dir.mkdir(parents=True, exist_ok=True)
        log_path = settings.log_dir / f"run_{datetime.now():%Y%m%d_%H%M%S}.log"

    if structlog is None:
        console = logging.StreamHandler(sys.stdout)
        console.setLevel(settings.log_level)
        console.setFormatter(logging.Formatter("%(levelname)-8s %(message)s"))
        root.addHandler(console)
        if log_path is not None:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(logging.Formatter(
                "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
                "%Y-%m-%d %H:%M:%S",
            ))
            root.addHandler(file_handler)
    else:
        shared_processors = [
            structlog.contextvars.merge_contextvars,
            structlog.stdlib.add_log_level,
            structlog.stdlib.add_logger_name,
            structlog.processors.TimeStamper(fmt="iso"),
        ]

        structlog.configure(
            processors=shared_processors + [
                structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
            ],
            wrapper_class=structlog.stdlib.BoundLogger,
            logger_factory=structlog.stdlib.LoggerFactory(),
            cache_logger_on_first_use=True,
        )

        bind_context(service=settings.service_name)

        if settings.log_format == "json":
            console_formatter = structlog.stdlib.ProcessorFormatter(
                processor=structlog.processors.JSONRenderer(),
                foreign_pre_chain=shared_processors,
            )
        else:
            console_formatter = structlog.stdlib.ProcessorFormatter(
                processor=structlog.dev.ConsoleRenderer(colors=sys.stdout.isatty()),
                foreign_pre_chain=shared_processors,
            )

        if settings.log_format == "text" and RichHandler is not None:
            console = RichHandler(
                console=Console(file=sys.stdout),
                rich_tracebacks=True,
                show_time=True,
                show_level=True,
                show_path=True,
            )
            console.setFormatter(console_formatter)
        else:
            console = logging.StreamHandler(sys.stdout)
            console.setFormatter(console_formatter)
        console.setLevel(settings.log_level)
        root.addHandler(console)

        if log_path is not None:
            file_handler = logging.FileHandler(log_path, encoding="utf-8")
            file_handler.setLevel(logging.DEBUG)
            file_handler.setFormatter(
                structlog.stdlib.ProcessorFormatter(
                    processor=structlog.processors.JSONRenderer(),
                    foreign_pre_chain=shared_processors,
                )
            )
            root.addHandler(file_handler)

    for noisy in ("httpx", "httpcore", "urllib3", "chromadb", "hnswlib",
                  "voyageai", "anthropic", "google", "sentence_transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    return log_path