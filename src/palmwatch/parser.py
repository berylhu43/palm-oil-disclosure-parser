"""Abstract base class for PDF parsers."""

import logging
from abc import ABC, abstractmethod
from enum import StrEnum
from typing import Any

import pandas as pd

from palmwatch.register import discover_subclasses, get_subclass

logger = logging.getLogger(__name__)


class ParseStatus(StrEnum):
    """Status of a single PDF parsing attempt."""

    SUCCESS = "success"
    FAILURE = "failure"
    ERROR = "error"


class Parser(ABC):
    """Abstract base class for PDF table parsers.

    Subclasses implement ``parse_pdf`` to convert the raw bytes of a
    single PDF into a pandas DataFrame.
    """

    @abstractmethod
    def parse_pdf(self, pdf_bytes: bytes) -> pd.DataFrame:
        """Parse a table from raw PDF bytes.

        Args:
            pdf_bytes: The raw bytes of a single PDF file.

        Returns:
            A DataFrame containing the table extracted from the PDF.
        """

    def parse_pdf_wrapper(
        self, pdf_bytes: bytes
    ) -> tuple[pd.DataFrame | None, ParseStatus]:
        """Run ``parse_pdf`` and return the result with a status.

        Args:
            pdf_bytes: The raw bytes of a single PDF file.

        Returns:
            A tuple of (DataFrame or None, ParseStatus).
        """
        try:
            result = self.parse_pdf(pdf_bytes)
        except Exception as e:
            logger.exception("Parsing failed with an exception: %s", e)
            return None, ParseStatus.ERROR
        if result is None or result.empty:
            return result, ParseStatus.FAILURE
        return result, ParseStatus.SUCCESS

    def metadata(self) -> dict[str, Any]:
        """Static metadata describing the parser."""
        return {
            "name": self.__class__.__name__,
            "description": self.__doc__,
            "parameters": self.parameters(),
        }

    def parameters(self) -> dict[str, Any]:
        """Parameters for the parser."""
        return {
            key: value
            for key, value in self.__dict__.items()
            if not callable(value) and not key.startswith("_")
        }


def discover_parsers() -> dict[str, type]:
    """Discover all concrete Parser subclasses in the parsers package."""
    from palmwatch import parsers as pkg

    return discover_subclasses(pkg, Parser)


def get_parser(name: str) -> type:
    """Get a specific Parser subclass by class name."""
    from palmwatch import parsers as pkg

    return get_subclass(name, pkg, Parser, label="parser")
