from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class Item:
    item_id: str
    features: Dict[str, float]


def build_feature_index(items: List[Item]) -> Dict[str, int]:
    feature_names = sorted({k for item in items for k in item.features.keys()})
    return {name: i for i, name in enumerate(feature_names)}


def to_vector(features: Dict[str, float], feature_index: Dict[str, int]) -> np.ndarray:
    vec = np.zeros(len(feature_index), dtype=float)
    for name, value in features.items():
        idx = feature_index.get(name)
        if idx is not None:
            vec[idx] = float(value)
    return vec


def normalize_prob(vec: np.ndarray) -> np.ndarray:
    total = float(np.sum(vec))
    return vec / total if total != 0.0 else vec


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def build_item_vectors(items: List[Item], normalize: bool = True) -> Dict[str, np.ndarray]:
    feature_index = build_feature_index(items)
    vectors: Dict[str, np.ndarray] = {}

    for item in items:
        v = to_vector(item.features, feature_index)
        vectors[item.item_id] = normalize_prob(v) if normalize else v

    return vectors


def recommend(
    target_id: str,
    vectors: Dict[str, np.ndarray],
    top_n: int = 5,
) -> List[Tuple[str, float]]:
    if target_id not in vectors:
        raise KeyError(f"Unknown target_id: {target_id}")

    target = vectors[target_id]
    scores: List[Tuple[str, float]] = []

    for item_id, vec in vectors.items():
        if item_id == target_id:
            continue
        scores.append((item_id, cosine_similarity(target, vec)))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_n]
