from src.features.sequence_features import count_mismatch, gc_content


def test_count_mismatch():
    assert count_mismatch("AAAA", "AAAT", length=4) == 1
    assert count_mismatch("ACGT", "ACGT", length=4) == 0


def test_gc_content():
    assert gc_content("ACGT") == 0.5
