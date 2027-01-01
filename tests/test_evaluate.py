import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "eval")))

from evaluate import _is_relevant, _percentile, _split_dataset


def test_boundary_matching_prevents_numeric_false_positives():
    assert _is_relevant({"text": "فازت البرازيل عام 2002"}, {"expected_substrings": ["2"]}) is False
    assert _is_relevant({"text": "فازت أوروغواي 2 مرات"}, {"expected_substrings": ["2"]}) is True
    assert _is_relevant({"text": "يوجد 110 آية"}, {"expected_substrings": ["10"]}) is False
    assert _is_relevant({"text": "عاصمة جورجيا هي تبليسي."}, {"expected_substrings": ["تبليسي"]}) is True
    assert _is_relevant({"text": "أحمد كتب المقال"}, {"expected_substrings": ["احمد"]}) is True


def test_gold_chunk_id_and_passage_matching():
    assert _is_relevant({"text": "wrong", "chunk_id": 42}, {"gold_chunk_id": 42, "expected_substrings": ["x"]}) is True
    assert _is_relevant({"text": "right x", "chunk_id": 7}, {"gold_chunk_id": 42, "expected_substrings": ["x"]}) is False
    assert _is_relevant({"text": "فقرة مرجعية مهمة"}, {"gold_passage": "فقرة مرجعية", "expected_substrings": []}) is True


def test_disjoint_reproducible_split_and_percentiles():
    data = [{"id": i} for i in range(500)]
    dev1 = _split_dataset(data, "dev", seed=42, dev_size=200, test_size=200)
    dev2 = _split_dataset(data, "dev", seed=42, dev_size=200, test_size=200)
    test = _split_dataset(data, "test", seed=42, dev_size=200, test_size=200)
    assert dev1 == dev2
    assert len(dev1) == 200 and len(test) == 200
    assert not ({d["id"] for d in dev1} & {t["id"] for t in test})
    assert _percentile([10, 20, 30, 40, 50], 50) == 30.0
    assert _percentile([10, 20, 30, 40, 50], 95) == 48.0
