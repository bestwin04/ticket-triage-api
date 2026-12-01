import pytest
from triage import model as M
from triage.data import LABELS


def test_accuracy_threshold(trained):
    assert trained[0].metrics["accuracy"] >= 0.9

def test_every_class_has_decent_f1(trained):
    per = trained[0].metrics["per_class"]
    for l in LABELS:
        assert per[l]["f1-score"] >= 0.8, l

@pytest.mark.parametrize("text,label", [
    ("I was charged twice and need a refund", "billing"),
    ("The app crashes with error 500 on startup", "technical"),
    ("I forgot my password and my account is locked", "account"),
    ("My package has not arrived and tracking is stuck", "shipping"),
    ("Great work, I love it. Suggestion: add dark mode", "feedback"),
])
def test_known_examples(trained, text, label):
    pipe = trained[0].pipeline
    assert M.predict(pipe, text)["category"] == label

def test_scores_sum_to_one(trained):
    r = M.predict(trained[0].pipeline, "refund please")
    assert sum(r["scores"].values()) == pytest.approx(1.0, abs=0.01)

def test_gibberish_flagged_for_review(trained):
    r = M.predict(trained[0].pipeline, "zxqv blorp wibble")
    assert r["needs_review"] is True

def test_urgent_priority(trained):
    assert M.predict(trained[0].pipeline, "URGENT the app is down")["priority"] == "high"

def test_batch_matches_single(trained):
    pipe = trained[0].pipeline
    texts = ["refund my payment", "app crashes on launch"]
    assert M.predict_batch(pipe, texts) == [M.predict(pipe, t) for t in texts]

def test_save_load_roundtrip(trained):
    res, d = trained
    loaded = M.load(d)
    t = "where is my order"
    assert M.predict(loaded, t) == M.predict(res.pipeline, t)

def test_load_missing_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        M.load(tmp_path)

def test_train_validates_lengths():
    with pytest.raises(ValueError):
        M.train(["a", "b"], ["x"])

def test_train_needs_two_classes():
    with pytest.raises(ValueError):
        M.train(["a", "b", "c", "d"], ["x"] * 4)
