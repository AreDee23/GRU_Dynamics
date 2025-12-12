"""Encoding models and utilities for macaque THINGS dataset."""

from .neural import NeuralData, load_neural_data, select_time_window
from .embeddings import (
    EmbeddingData,
    load_embeddings,
    get_layer_names,
    get_trial_embeddings,
)
from .models import EncodingResults, run_ridge_encoding
from .eval import plot_layer_performance