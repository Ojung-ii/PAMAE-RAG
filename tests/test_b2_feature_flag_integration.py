from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from pamae_rag.config import AppConfig, PamaeConfig, load_config, validate_config
from pamae_rag.data.schema import EvidenceNode, QueryExample
from pamae_rag.pipeline import run_query_pamae
from pamae_rag.qa.generator import PROMPT_HASH
from pamae_rag.semantic.b2_feature_flag import (
    B2_CANDIDATE_POOL,
    B2_EMBEDDING_DIM,
    B2_MODEL_ID,
    B2_ORDERING,
    B2_RENDERER,
    validate_b2_cache,
)
from pamae_rag.semantic.compatible_embedding_cache import CompatibleEmbeddingCache, make_metadata

EXPECTED_COMMON_QA_HASH = "31e4b446be8b00a4989078fb4a957bc61b19bf4b8014674e2baad4612cc4396d"


def _vector(dim: int, active: int) -> np.ndarray:
    out = np.zeros(dim, dtype=np.float32)
    out[active] = 1.0
    return out


def _node(node_id: str, embedding: list[float], relevance: float) -> EvidenceNode:
    return EvidenceNode(
        node_id=node_id,
        text=f"{node_id} evidence text",
        embedding=np.asarray(embedding, dtype=float),
        relevance=relevance,
        token_count=8,
        node_type="chunk",
        is_anchor_candidate=True,
        metadata={"title": node_id},
    )


def _cache(root, *, dim: int = B2_EMBEDDING_DIM, model_id: str = B2_MODEL_ID) -> CompatibleEmbeddingCache:
    return CompatibleEmbeddingCache.create(
        root,
        make_metadata(
            model_id=model_id,
            model_revision="test-revision",
            embedding_dim=dim,
            dataset="toy",
            pooling="nv_embed_encode",
        ),
    )


def test_default_configs_do_not_enable_b2() -> None:
    cfg = load_config("configs/default.yaml")
    assert cfg.pamae.renderer != B2_RENDERER
    assert cfg.pamae.semantic_candidate_pool == "none"

    current_cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_refine_cell.yaml")
    assert current_cfg.pamae.renderer == "cell_top_rho"


def test_b2_feature_config_loads_with_explicit_flags() -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml")
    assert cfg.pamae.renderer == B2_RENDERER
    assert cfg.pamae.renderer_mode == B2_RENDERER
    assert cfg.pamae.semantic_candidate_pool == B2_CANDIDATE_POOL
    assert cfg.pamae.semantic_ordering == B2_ORDERING
    assert cfg.pamae.semantic_embedding_model == B2_MODEL_ID
    assert cfg.pamae.semantic_embedding_dim == B2_EMBEDDING_DIM
    assert cfg.pamae.semantic_runtime_mode == "production"


def test_b2_invalid_feature_combinations_fail() -> None:
    with pytest.raises(ValueError, match="semantic_candidate_pool"):
        validate_config(
            AppConfig(
                pamae=PamaeConfig(
                    renderer=B2_RENDERER,
                    renderer_mode=B2_RENDERER,
                    semantic_candidate_pool="support_tree_only",
                    semantic_ordering=B2_ORDERING,
                    semantic_embedding_model=B2_MODEL_ID,
                    semantic_embedding_dim=B2_EMBEDDING_DIM,
                )
            )
        )

    with pytest.raises(ValueError, match="semantic_ordering"):
        validate_config(
            AppConfig(
                pamae=PamaeConfig(
                    renderer=B2_RENDERER,
                    renderer_mode=B2_RENDERER,
                    semantic_candidate_pool=B2_CANDIDATE_POOL,
                    semantic_ordering="weighted_score",
                    semantic_embedding_model=B2_MODEL_ID,
                    semantic_embedding_dim=B2_EMBEDDING_DIM,
                )
            )
        )


def test_b2_order_gap_diagnostic_renderers_require_fixed_b2_semantic_flags() -> None:
    validate_config(
        AppConfig(
            pamae=PamaeConfig(
                renderer="tree_local_shell_interleave",
                renderer_mode="tree_local_shell_interleave",
                semantic_candidate_pool=B2_CANDIDATE_POOL,
                semantic_ordering=B2_ORDERING,
                semantic_embedding_model=B2_MODEL_ID,
                semantic_embedding_dim=B2_EMBEDDING_DIM,
            )
        )
    )

    with pytest.raises(ValueError, match="semantic_candidate_pool"):
        validate_config(
            AppConfig(
                pamae=PamaeConfig(
                    renderer="tree_local_shell_round_robin",
                    renderer_mode="tree_local_shell_round_robin",
                    semantic_candidate_pool="support_tree_plus_shell2",
                    semantic_ordering=B2_ORDERING,
                    semantic_embedding_model=B2_MODEL_ID,
                    semantic_embedding_dim=B2_EMBEDDING_DIM,
                )
            )
        )


def test_b2_embedding_cache_validation_rejects_legacy_128d(tmp_path) -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml")
    cache = _cache(tmp_path, dim=128)

    with pytest.raises(ValueError, match="dimension mismatch"):
        validate_b2_cache(cfg, cache)


def test_b2_embedding_cache_validation_accepts_nv_embed_v2(tmp_path) -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml")
    cache = _cache(tmp_path)
    validation = validate_b2_cache(cfg, cache).to_json()

    assert validation["embedding_model_id"] == B2_MODEL_ID
    assert validation["embedding_dim"] == B2_EMBEDDING_DIM
    assert validation["legacy_128d_used"] is False
    assert validation["all_vectors_l2_normalized"] is True


def test_b2_missing_semantic_cache_fails_loudly(monkeypatch) -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml")
    cfg = replace(
        cfg,
        universe=replace(cfg.universe, max_nodes=10, min_relevance_mass=1.0),
        pamae=replace(
            cfg.pamae,
            k=2,
            num_samples=2,
            sample_size_per_k=4,
            sample_size_cap=4,
            max_context_tokens=64,
            max_context_nodes=None,
        ),
    )
    nodes = (
        _node("c0", [1.0, 0.0], 0.45),
        _node("c1", [0.9, 0.1], 0.35),
        _node("c2", [0.0, 1.0], 0.15),
        _node("c3", [0.1, 0.9], 0.05),
    )
    example = QueryExample(query_id="q", query="question", nodes=nodes, answer="evidence")
    monkeypatch.delenv("PAMAE_SEMANTIC_CACHE_DIR", raising=False)

    with pytest.raises(ValueError, match="requires PAMAE_SEMANTIC_CACHE_DIR"):
        run_query_pamae(example, cfg)


def test_current_renderer_does_not_require_or_validate_semantic_cache(monkeypatch) -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_refine_cell.yaml")
    cfg = replace(
        cfg,
        universe=replace(cfg.universe, max_nodes=10, min_relevance_mass=1.0),
        pamae=replace(
            cfg.pamae,
            renderer="current_renderer",
            renderer_mode="current_renderer",
            k=2,
            num_samples=2,
            sample_size_per_k=4,
            sample_size_cap=4,
            max_context_tokens=64,
            max_context_nodes=None,
        ),
    )
    nodes = (
        _node("c0", [1.0, 0.0], 0.45),
        _node("c1", [0.9, 0.1], 0.35),
        _node("c2", [0.0, 1.0], 0.15),
        _node("c3", [0.1, 0.9], 0.05),
    )
    example = QueryExample(query_id="q", query="question", nodes=nodes, answer="evidence")
    monkeypatch.delenv("PAMAE_SEMANTIC_CACHE_DIR", raising=False)

    def fail_if_called(*args, **kwargs):  # pragma: no cover - assertion helper
        raise AssertionError("current_renderer must not validate B2 semantic cache")

    monkeypatch.setattr("pamae_rag.pipeline.validate_b2_cache", fail_if_called)

    result = run_query_pamae(example, cfg)

    assert result.context_node_ids
    assert result.diagnostics["renderer"] == "cell_top_rho"
    assert "embedding_model_id" not in result.diagnostics


def test_common_qa_prompt_hash_is_fixed() -> None:
    assert PROMPT_HASH == EXPECTED_COMMON_QA_HASH


def test_b2_config_path_runs_in_production_mode_with_cache(monkeypatch, tmp_path) -> None:
    cfg = load_config("configs/content_graph/2wikimultihopqa_content_graph_b2_semantic_carrier.yaml")
    cfg = replace(
        cfg,
        universe=replace(cfg.universe, max_nodes=10, min_relevance_mass=1.0),
        pamae=replace(
            cfg.pamae,
            k=2,
            num_samples=2,
            sample_size_per_k=4,
            sample_size_cap=4,
            max_context_tokens=64,
            max_context_nodes=None,
        ),
    )
    nodes = (
        _node("c0", [1.0, 0.0], 0.45),
        _node("c1", [0.9, 0.1], 0.35),
        _node("c2", [0.0, 1.0], 0.15),
        _node("c3", [0.1, 0.9], 0.05),
    )
    example = QueryExample(query_id="q", query="question", nodes=nodes, answer="evidence")
    cache = _cache(tmp_path)
    cache.set_query("q", _vector(B2_EMBEDDING_DIM, 0))
    for pos, node in enumerate(nodes):
        cache.set_chunk(node.node_id, _vector(B2_EMBEDDING_DIM, min(pos, B2_EMBEDDING_DIM - 1)))
    monkeypatch.setenv("PAMAE_SEMANTIC_CACHE_DIR", str(tmp_path))

    result = run_query_pamae(example, cfg)

    assert result.context_node_ids
    assert result.diagnostics["runtime_mode"] == "production"
    assert result.diagnostics["renderer"] == B2_RENDERER
    assert result.diagnostics["graph_constraint"] == "T_q union S1"
    assert result.diagnostics["legacy_128d_used"] is False
    assert result.diagnostics["embedding_model_id"] == B2_MODEL_ID
