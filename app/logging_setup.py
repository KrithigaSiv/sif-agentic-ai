"""Logging configuration for SIF Precursor Detection System.

Provides structured logging with timestamps, agent step durations,
input summaries, and error tracking.
"""

import logging
import sys
import time
from typing import Any, Callable
from app.config import settings

# Configure root logger
LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(name)s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

logging.basicConfig(
    level=getattr(logging, settings.LOG_LEVEL.upper(), logging.INFO),
    format=LOG_FORMAT,
    datefmt=DATE_FORMAT,
    handlers=[
        logging.StreamHandler(sys.stdout),
    ],
)


def get_logger(name: str) -> logging.Logger:
    """Return a logger configured with application formatting."""
    return logging.getLogger(name)


class AgentStepLogger:
    """Context manager or helper to record and log agent step execution metrics."""

    def __init__(self, agent_name: str, step_name: str, logger: logging.Logger = None):
        self.agent_name = agent_name
        self.step_name = step_name
        self.logger = logger or get_logger(f"agent.{agent_name}")
        self.start_time = 0.0

    def __enter__(self):
        self.start_time = time.perf_counter()
        self.logger.info(f"START: [{self.agent_name}] -> {self.step_name}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = time.perf_counter() - self.start_time
        if exc_type is not None:
            self.logger.error(
                f"FAILED: [{self.agent_name}] -> {self.step_name} in {duration:.3f}s: {exc_val}"
            )
        else:
            self.logger.info(
                f"COMPLETED: [{self.agent_name}] -> {self.step_name} in {duration:.3f}s"
            )
        return False  # Do not suppress exceptions

