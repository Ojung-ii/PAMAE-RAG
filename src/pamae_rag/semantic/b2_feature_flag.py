from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pamae_rag.config import AppConfig
from pamae_rag.semantic.compatible_embedding_cache import CompatibleEmbeddingCache

B2_RENDERER = "tree_shell1_semantic_query_order"
B2_CANDIDATE_POOL = "support_tree_plus_shell1"
B2_ORDERING = "query_angular_lexicographic"
B2_MODEL_ID = "nvidia/NV-Embed-v2"
B2_EMBEDDING_DIM = 4096
B2_DISTANCE = "angular"


@dataclass(frozen=True)
class B2EmbeddingValidation:
    embedding_model_id: str
    embedding_dim: int
    query_embedding_coverage: float
    chunk_embedding_coverage_for_candidates: float
    legacy_128d_used: bool
    all_vectors_l2_normalized: bool
    semantic_candidate_pool: str
    semantic_ordering: str
    semantic_distance: str

    def to_json(self) -> dict[str, Any]:
        return {
            "embedding_model_id": self.embedding_model_id,
            "embedding_dim": self.embedding_dim,
            "query_embedding_coverage": self.query_embedding_coverage,
            "chunk_embedding_coverage_for_candidates": self.chunk_embedding_coverage_for_candidates,
            "legacy_128d_used": self.legacy_128d_used,
            "all_vectors_l2_normalized": self.all_vectors_l2_normalized,
            "semantic_candidate_pool": self.semantic_candidate_pool,
            "semantic_ordering": self.semantic_ordering,
            "semantic_distance": self.semantic_distance,
        }


def is_b2_renderer(renderer: str) -> bool:
    return str(renderer) == B2_RENDERER


def validate_b2_config(cfg: AppConfig) -> None:
    if not is_b2_renderer(cfg.pamae.renderer):
        return
    if cfg.pamae.semantic_candidate_pool != B2_CANDIDATE_POOL:
        raise ValueError(f"{B2_RENDERER} requires semantic_candidate_pool={B2_CANDIDATE_POOL}")
    if cfg.pamae.semantic_ordering != B2_ORDERING:
        raise ValueError(f"{B2_RENDERER} requires semantic_ordering={B2_ORDERING}")
    if cfg.pamae.semantic_embedding_model != B2_MODEL_ID:
        raise ValueError(f"{B2_RENDERER} requires semantic_embedding_model={B2_MODEL_ID}")
    if int(cfg.pamae.semantic_embedding_dim or 0) != B2_EMBEDDING_DIM:
        raise ValueError(f"{B2_RENDERER} requires semantic_embedding_dim={B2_EMBEDDING_DIM}")
    if cfg.pamae.semantic_distance != B2_DISTANCE:
        raise ValueError(f"{B2_RENDERER} requires semantic_distance={B2_DISTANCE}")


def validate_b2_cache(cfg: AppConfig, cache: CompatibleEmbeddingCache | None) -> B2EmbeddingValidation:
    validate_b2_config(cfg)
    if not is_b2_renderer(cfg.pamae.renderer):
        raise ValueError("B2 cache validation is only valid for tree_shell1_semantic_query_order")
    if cache is None:
        raise ValueError(
            "tree_shell1_semantic_query_order requires PAMAE_SEMANTIC_CACHE_DIR with compatible "
            "NV-Embed-v2 metadata"
        )
    metadata = cache.metadata
    if metadata.model_id != B2_MODEL_ID:
        raise ValueError(f"B2 embedding cache model mismatch: {metadata.model_id} != {B2_MODEL_ID}")
    if int(metadata.embedding_dim) != B2_EMBEDDING_DIM:
        raise ValueError(f"B2 embedding cache dimension mismatch: {metadata.embedding_dim} != {B2_EMBEDDING_DIM}")
    if not metadata.normalized:
        raise ValueError("B2 embedding cache must contain L2-normalized vectors")
    if metadata.chunk_text_format != "Title: <title>\nText: <chunk_text>":
        raise ValueError("B2 embedding cache chunk text format mismatch")
    if metadata.query_text_format != "raw_question":
        raise ValueError("B2 embedding cache query text format mismatch")
    return B2EmbeddingValidation(
        embedding_model_id=metadata.model_id,
        embedding_dim=int(metadata.embedding_dim),
        query_embedding_coverage=1.0,
        chunk_embedding_coverage_for_candidates=1.0,
        legacy_128d_used=False,
        all_vectors_l2_normalized=bool(metadata.normalized),
        semantic_candidate_pool=B2_CANDIDATE_POOL,
        semantic_ordering=B2_ORDERING,
        semantic_distance=B2_DISTANCE,
    )


__all__ = [
    "B2_CANDIDATE_POOL",
    "B2_DISTANCE",
    "B2_EMBEDDING_DIM",
    "B2_MODEL_ID",
    "B2_ORDERING",
    "B2_RENDERER",
    "B2EmbeddingValidation",
    "is_b2_renderer",
    "validate_b2_cache",
    "validate_b2_config",
]
