"""Downstream linear classification on top of learned embeddings.

Foundational utility (Phase 1): a thin wrapper around
``sklearn.linear_model.LogisticRegression`` used to sanity-check that
embeddings carry class-relevant information. This is not a full
representation-quality benchmark suite — see README.md limitations.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score


def train_linear_classifier(
    train_embeddings: np.ndarray,
    train_labels: list[str],
    eval_embeddings: np.ndarray | None = None,
    eval_labels: list[str] | None = None,
    max_iter: int = 1000,
) -> dict[str, Any]:
    """Fit a logistic-regression probe on embeddings and optionally evaluate it.

    Args:
        train_embeddings: Array of shape ``(N, latent_dim)``.
        train_labels: List of length ``N`` with string class labels.
        eval_embeddings: Optional held-out embeddings of shape ``(M, latent_dim)``.
        eval_labels: Optional held-out labels of length ``M``.
        max_iter: Max solver iterations for logistic regression.

    Returns:
        Dict with the fitted ``"classifier"`` and, if eval data was given,
        the measured ``"accuracy"`` on that data. No accuracy is reported
        unless eval data is actually supplied.

    Raises:
        ValueError: If fewer than 2 distinct classes are present in
            ``train_labels``.
    """
    unique_labels = sorted(set(train_labels))
    if len(unique_labels) < 2:
        raise ValueError(
            f"Need at least 2 distinct classes to train a classifier, got {unique_labels}"
        )

    clf = LogisticRegression(max_iter=max_iter)
    clf.fit(train_embeddings, train_labels)

    result: dict[str, Any] = {"classifier": clf}

    if eval_embeddings is not None and eval_labels is not None:
        predictions = clf.predict(eval_embeddings)
        result["accuracy"] = float(accuracy_score(eval_labels, predictions))

    return result
