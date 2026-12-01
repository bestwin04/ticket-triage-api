import pytest
from triage.data import LABELS, generate_tickets


def test_deterministic():
    assert generate_tickets(10, seed=1) == generate_tickets(10, seed=1)

def test_seed_changes_output():
    assert generate_tickets(10, seed=1) != generate_tickets(10, seed=2)

def test_balanced_classes():
    _, y = generate_tickets(7)
    assert all(y.count(l) == 7 for l in LABELS)

def test_lengths_match():
    x, y = generate_tickets(5)
    assert len(x) == len(y) == 5 * len(LABELS)

def test_invalid_n():
    with pytest.raises(ValueError):
        generate_tickets(0)
