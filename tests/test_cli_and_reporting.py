"""Tests for the CLI and reporting helpers."""

import csv

from videorobust.cli import main
from videorobust.reporting import markdown_table, write_csv, write_summary_markdown


class TestReporting:
    def test_write_csv_roundtrip(self, tmp_path):
        rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
        path = write_csv(tmp_path / "r.csv", rows)
        with path.open() as fh:
            loaded = list(csv.DictReader(fh))
        assert loaded == [{"a": "1", "b": "x"}, {"a": "2", "b": "y"}]

    def test_markdown_table(self):
        md = markdown_table([{"name": "blur", "acc": "40.0%"}], ["name", "acc"])
        assert md.splitlines()[0] == "| name | acc |"
        assert "| blur | 40.0% |" in md

    def test_summary_markdown_contains_accuracy(self, tmp_path):
        path = write_summary_markdown(
            tmp_path / "s.md", [{"perturbation": "blur", "accuracy": 0.4}],
            clean_accuracy=1.0,
        )
        text = path.read_text()
        assert "Clean accuracy" in text and "blur" in text


class TestCLI:
    def test_demo_writes_outputs(self, tmp_path):
        out = tmp_path / "results"
        rc = main(["demo", "--out", str(out), "--n-per-class", "2"])
        assert rc == 0
        for fname in ("results.csv", "summary.csv", "summary.md"):
            assert (out / fname).exists()

    def test_evaluate_with_config(self, tmp_path):
        cfg = tmp_path / "exp.yaml"
        cfg.write_text(
            "seed: 0\n"
            "model: {type: template, n_classes: 3}\n"
            "dataset: {type: synthetic, n_per_class: 2}\n"
            "perturbations:\n"
            "  - {name: gaussian_blur, intensities: [2.0]}\n"
            "  - {name: frame_dropout, intensities: [0.4]}\n"
            f"output: {{dir: {tmp_path / 'out'}}}\n"
        )
        rc = main(["evaluate", "--config", str(cfg)])
        assert rc == 0
        assert (tmp_path / "out" / "summary.md").exists()

    def test_unknown_perturbation_rejected(self, tmp_path):
        cfg = tmp_path / "bad.yaml"
        cfg.write_text("perturbations: [{name: missile_command}]\n")
        try:
            main(["evaluate", "--config", str(cfg)])
            raised = False
        except SystemExit as exc:
            raised = True
            assert "missile_command" in str(exc.code)
        assert raised
