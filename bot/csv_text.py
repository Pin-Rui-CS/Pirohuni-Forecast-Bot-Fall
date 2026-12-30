"""Reading CSV text the bot did not write itself.

Python's csv module refuses any cell over 131,072 characters. On 2026-12-22 one
such cell ended a whole research agent (Q47303: "field larger than field
limit"). The size of a downloaded file is already limited by its fetcher, so
there is no second limit on a single cell here.
"""
from __future__ import annotations

import csv
import io

csv.field_size_limit(2**31 - 1)  # the largest value Windows accepts


def csv_rows(text: str, delimiter: str = ",") -> list[list[str]]:
    """The rows of `text`; raises csv.Error when it cannot be read as CSV."""
    return list(csv.reader(io.StringIO(text), delimiter=delimiter))
