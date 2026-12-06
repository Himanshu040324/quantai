"""
FinBERT inference. The ONLY file in the service that imports torch /
transformers, and it does so lazily inside FinBertScorer — so importing
the sentiment module (router, aggregation, tests) never needs them.

Inference only: the pre-trained ProsusAI/finbert checkpoint is used as-is.
This is intentionally run offline (scripts/score_sentiment.py), with only
the resulting scores stored in Mongo; torch + a BERT checkpoint are too
close to the 512 MB free-tier RAM cap to load at request time.
"""
from __future__ import annotations

import logging
from typing import Protocol, Sequence

from modules.sentiment.internal.constants import BATCH_SIZE, FINBERT_MODEL_NAME, MAX_TOKENS
from modules.sentiment.internal.schemas import HeadlinePrediction

logger = logging.getLogger("quantai.sentiment.finbert")


class HeadlineScorer(Protocol):
    """Anything that turns headlines into class probabilities. Lets tests
    and the service use a stub instead of the real model."""

    model_name: str

    def score(self, texts: Sequence[str]) -> list[HeadlinePrediction]: ...


def rows_to_predictions(
    prob_rows: Sequence[Sequence[float]], id2label: dict[int, str]
) -> list[HeadlinePrediction]:
    """
    Map softmax rows to named predictions using the model's OWN id2label,
    never a hard-coded column order (checkpoints differ). Pure: no torch.
    """
    names = {int(i): str(label).lower() for i, label in id2label.items()}
    missing = {"positive", "negative", "neutral"} - set(names.values())
    if missing:
        raise ValueError(f"model labels {sorted(names.values())} lack {sorted(missing)}")

    out: list[HeadlinePrediction] = []
    for row in prob_rows:
        by_label = {names[i]: float(p) for i, p in enumerate(row)}
        out.append(
            HeadlinePrediction(
                positive=by_label["positive"],
                negative=by_label["negative"],
                neutral=by_label["neutral"],
            )
        )
    return out


class FinBertScorer:
    """Loads the checkpoint once on first use (downloads ~440 MB the first time)."""

    def __init__(
        self,
        model_name: str = FINBERT_MODEL_NAME,
        batch_size: int = BATCH_SIZE,
        max_tokens: int = MAX_TOKENS,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.max_tokens = max_tokens
        self._tokenizer = None
        self._model = None

    def _load(self) -> None:
        if self._model is not None:
            return
        try:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError(
                "FinBERT needs torch and transformers: "
                "pip install -r requirements-ml.txt"
            ) from exc
        logger.info("Loading %s", self.model_name)
        self._tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name)
        self._model.eval()

    def score(self, texts: Sequence[str]) -> list[HeadlinePrediction]:
        if not texts:
            return []
        self._load()
        import torch

        predictions: list[HeadlinePrediction] = []
        for start in range(0, len(texts), self.batch_size):
            batch = list(texts[start : start + self.batch_size])
            encoded = self._tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_tokens,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = self._model(**encoded).logits
            probs = torch.softmax(logits, dim=-1).tolist()
            predictions.extend(rows_to_predictions(probs, self._model.config.id2label))
        return predictions
