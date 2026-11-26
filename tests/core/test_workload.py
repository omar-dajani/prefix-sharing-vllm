import pytest

from vllm.core.workload import WorkloadTagger


def test_label_from_request_id():
    tagger = WorkloadTagger("label", 16)
    assert tagger.tag("cmpl-traceB-conv12-turn0-0", []) == "traceB"
    assert tagger.tag("sharegpt-conv5-turn1", []) == "sharegpt"
    assert tagger.tag("cmpl-conv5-turn1-0", []) == "unknown"
    assert tagger.tag("cmpl-abc123", []) == "unknown"


def test_prefix_groups_after_enough_requests():
    tagger = WorkloadTagger("prefix", 4, min_group=3)
    system = [1, 2, 3, 4]
    tags = [tagger.tag("x", system + [9, i]) for i in range(4)]
    assert tags[:2] == ["other", "other"]
    assert tags[2] == tags[3] != "other"
    assert tagger.tag("x", [5, 6, 7, 8]) == "other"


def test_none_puts_everything_together():
    tagger = WorkloadTagger("none", 16)
    assert tagger.tag("traceB-conv1-turn0", [1]) == "all"


def test_unknown_grouping():
    with pytest.raises(ValueError):
        WorkloadTagger("bogus", 16)
