import pytest
from triage.train import main, read_csv
from triage import model as M


def _write(p, rows):
    p.write_text("text,label\n" + "\n".join(f'"{t}",{l}' for t, l in rows) + "\n")


def test_cli_synthetic(tmp_path):
    assert main(["--out", str(tmp_path), "--per-class", "20"]) == 0
    assert (tmp_path / "model.joblib").exists() and (tmp_path / "metrics.json").exists()

def test_cli_csv(tmp_path):
    rows = [(f"refund payment charge {i}", "billing") for i in range(15)] + \
           [(f"app crash error bug {i}", "technical") for i in range(15)]
    csv_path = tmp_path / "d.csv"
    _write(csv_path, rows)
    assert main(["--csv", str(csv_path), "--out", str(tmp_path / "m")]) == 0
    assert M.predict(M.load(tmp_path / "m"), "refund the charge")["category"] == "billing"

def test_read_csv_skips_blank_rows(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text('text,label\n"hi",a\n"",b\n"yo",\n')
    assert read_csv(str(p)) == (["hi"], ["a"])

def test_read_csv_bad_columns(tmp_path):
    p = tmp_path / "d.csv"
    p.write_text("a,b\n1,2\n")
    with pytest.raises(ValueError):
        read_csv(str(p))
