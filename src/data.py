"""Load and cache the Bitext Customer Service dataset as a pandas DataFrame."""

from __future__ import annotations

import pandas as pd
from datasets import load_dataset

_df: pd.DataFrame | None = None


def get_df() -> pd.DataFrame:
    """Return the Bitext dataset as a pandas DataFrame (cached after first load).

    Downloads the dataset via HuggingFace datasets on first call; subsequent calls
    return the in-memory singleton. Columns used: category, intent, instruction, response.
    """
    global _df
    if _df is None:
        ds = load_dataset(
            "bitext/Bitext-customer-support-llm-chatbot-training-dataset",
            trust_remote_code=True,
        )
        _df = ds["train"].to_pandas()
    return _df
