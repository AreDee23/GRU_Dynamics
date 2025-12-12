from __future__ import annotations

from dataclasses import dataclass
from os import path
from typing import Any

import numpy as np
import pickle as pkl


@dataclass
class EmbeddingData:
    """Container for model embeddings and metadata."""

    model_name: str
    stimulus_names: list[str]
    embeddings: dict[str, np.ndarray]  # layer -> (n_stim, ...)
    selected_layers: list[str]


def load_embeddings(
    model_name: str,
    embedding_folder: str = "./datasets/embeddings",
) -> EmbeddingData:
    """Load precomputed embeddings for a given model.

    Parameters
    ----------
    model_name:
        Name of the embedding model (e.g. 'resnet18').
    embedding_folder:
        Base folder where embeddings are stored.

    Returns
    -------
    EmbeddingData
        Structured embedding container.
    """
    embedding_path = path.join(
        embedding_folder,
        model_name,
        f"embeddings-{model_name}.pkl",
    )
    
    with open(embedding_path, "rb") as f:
        data: dict[str, Any] = pkl.load(f)

    return EmbeddingData(
        model_name=model_name,
        stimulus_names=list(data["stimulus_names"]),
        embeddings=data["embeddings"],
        selected_layers=list(data["selected_nodes"]),
    )


def get_layer_names(embedding_data: EmbeddingData) -> list[str]:
    """Return available layer names for the given embedding data."""
    return list(embedding_data.selected_layers)


def _pool_layer_features(
    layer_array: np.ndarray,
    pooling: str = "gap",
) -> np.ndarray:
    """Pool spatial dimensions of a layer to obtain flat feature vectors.

    Parameters
    ----------
    layer_array:
        Layer activations, shape either:
        - (n_stim, C, H, W) for conv layers
        - (n_stim, D) for already-flat layers (e.g. fc)
    pooling:
        Pooling method. Currently only:
        - 'gap': global average pooling over H and W (for 4D inputs)
        For 2D inputs, 'gap' is a no-op.

    Returns
    -------
    features:
        Pooled feature matrix of shape (n_stim, d_features).
    """
    if layer_array.ndim == 4:
        if pooling != "gap":
            raise ValueError(f"Unsupported pooling '{pooling}' for 4D data.")
        # (n_stim, C, H, W) -> (n_stim, C)
        return layer_array.mean(axis=(2, 3))

    if layer_array.ndim == 2:
        # already flat, return as-is
        return layer_array

    raise ValueError(
        f"Unexpected layer array shape {layer_array.shape}. "
        "Expected 2D or 4D tensor."
    )


def get_trial_embeddings(
    embedding_data: EmbeddingData,
    layer: str,
    im_number: np.ndarray,
    pooling: str = "gap",
) -> np.ndarray:
    """Get trial-wise embeddings for a specific layer.

    Parameters
    ----------
    embedding_data:
        Loaded EmbeddingData.
    layer:
        Layer name to use (must be in `embedding_data.selected_layers`).
    im_number:
        Array of stimulus IDs per trial (1-based, as returned by
        `load_data.load_data`).
    pooling:
        Pooling method, passed to `_pool_layer_features`.

    Returns
    -------
    embeddings_per_trial:
        Feature matrix of shape (n_trials, d_features).
    """
    if layer not in embedding_data.embeddings:
        available = ", ".join(sorted(embedding_data.embeddings.keys()))
        raise KeyError(
            f"Layer '{layer}' not found in embeddings. "
            f"Available layers: {available}"
        )

    layer_array = embedding_data.embeddings[layer]
    stim_features = _pool_layer_features(layer_array, pooling=pooling)

    # im_number is 1-based (MATLAB convention); convert to 0-based indices
    if im_number.min() < 1:
        raise ValueError(
            "im_number appears to be 0-based or invalid. "
            "Expected values starting at 1."
        )
    if im_number.max() > stim_features.shape[0]:
        raise ValueError(
            f"im_number contains values up to {im_number.max()}, "
            f"but only {stim_features.shape[0]} stimuli are available."
        )

    embeddings_per_trial = stim_features[im_number - 1]  # (n_trials, d_features)
    return embeddings_per_trial
