# infrastructure/logging.py

import logging
import sys
from typing import Any


LOGGING_CONFIG: dict[str, Any] = {
    "version": 1,
    "disable_existing_loggers": False,
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S"
        },
        "detailed": {
            "format": "%(asctime)s [%(levelname)s] %(name)s %(filename)s:%(lineno)d: %(message)s",
            "datefmt": "%Y-%m-%d %H:%M:%S"
        }
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "stream": sys.stdout,
            "formatter": "standard",
            "level": "DEBUG"
        },
        #"file": {
        #    "class": "logging.handlers.RotatingFileHandler",
        #    "filename": "/var/logs/app.log",
        #    "maxBytes": 10_485_760,  # 10MB
        #    "backupCount": 5,
        #    "formatter": "detailed",
        #    "level": "INFO"
        #}
    },
    "loggers": {
        "uvicorn": {
            "handlers": ["console"],
            "level": "INFO",
            "propagate": False
        },
        "sqlalchemy.engine": {
            "handlers": ["console"],
            "level": "WARNING",  # passe à DEBUG pour voir les requêtes SQL
            "propagate": False
        },
        "": {
            "handlers": ["console"],
            "level": "DEBUG",
            "propagate": False
        }
    },
    "root": {
        "handlers": ["console"],
        "level": "INFO"
    }
}


def setup_logging():
    logging.config.dictConfig(LOGGING_CONFIG)