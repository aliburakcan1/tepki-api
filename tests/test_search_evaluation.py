import pytest

from app.search_evaluation import (
    Dataset, QueryCase, Result, SimilarCase, SORTS, build_dataset,
    digest, percentile, quality, require_dev, summarize,
)


def test_quality_uses_graded_gain_and_penalizes_unjudged_and_missing_results():
    judgments = {"1": 2, "2": 1, "3": 0}
    perfect = quality(["1", "2"], judgments)
    assert perfect["recall_at_10"] == 1
    assert perfect["ndcg_at_5"] == 1
    assert perfect["precision_at_6"] == pytest.approx(2 / 6)
    worse = quality(["3", "9", "2"], judgments)
    assert worse["recall_at_10"] == .5
    assert 0 < worse["ndcg_at_5"] < .2
    assert worse["judged_coverage_at_6"] == pytest.approx(2 / 3)
    assert quality([], judgments)["zero_result"] == 1
    with pytest.raises(ValueError, match="duplicate"):
        quality(["1", "1"], judgments)


def test_capture_replay_requires_all_sorts_and_is_deterministic():
    dataset = Dataset(
        label_kind="metadata_proxy", provenance="test", catalog_sha256=digest([]),
        queries=[QueryCase(id="q1", query="tepki", category="tags", judgments={"1": 2})],
        similar=[SimilarCase(source_id="2", judgments={"1": 1, "3": 0})],
    )
    rows = [
        Result(kind="search", case_id="q1", sort=sort, tweet_ids=["1"], latency_ms=4,
               search_backend="qdrant", fallback_used=False)
        for sort in SORTS
    ] + [Result(kind="similar", case_id="2", tweet_ids=["1", "3"], latency_ms=8,
                search_backend="mongodb", fallback_used=True)]
    report = summarize(dataset, rows)
    assert report == summarize(dataset, [Result.model_validate(row.model_dump()) for row in rows])
    assert report["search"]["relevance"]["recall_at_10"] == 1
    assert report["similar"]["precision_at_6"] == pytest.approx(1 / 6)
    assert report["similar"]["fallback_requests"] == 1
    assert percentile([1, 2, 3, 4], .95) == pytest.approx(3.85)
    with pytest.raises(ValueError, match="exactly one"):
        summarize(dataset, rows[:-1])


def test_dataset_is_stable_balanced_and_labels_are_not_claimed_as_human():
    catalog = [
        {"tweet_id": str(i), "title": f"tepki {i}", "people": [f"kisi {i % 12}"],
         "program": [f"program {i % 13}"], "tags": [f"etiket {i % 15}"],
         "sport": [f"spor {i % 14}"]}
        for i in range(1, 61)
    ]
    dataset = build_dataset(catalog)
    assert dataset == build_dataset(list(reversed(catalog)))
    assert 50 <= len(dataset.queries) <= 100
    assert len(dataset.similar) == 30
    assert dataset.label_kind == "metadata_proxy"
    assert {case.category for case in dataset.queries} == {
        "title", "people", "program", "tags", "sport", "natural_language",
    }
    for case in dataset.similar:
        assert case.source_id not in case.judgments
        assert 0 in case.judgments.values()
        assert any(grade > 0 for grade in case.judgments.values())


def test_evaluator_refuses_production_and_enabled_catalog_writers(monkeypatch):
    from app.config import settings
    monkeypatch.setattr(settings, "app_env", "prod")
    with pytest.raises(ValueError, match="restricted"):
        require_dev()
    monkeypatch.setattr(settings, "app_env", "dev")
    monkeypatch.setattr(settings, "atlas_database", "reaction-dev")
    monkeypatch.setattr(settings, "qdrant_sync_enabled", True)
    with pytest.raises(ValueError, match="Disable"):
        require_dev()
