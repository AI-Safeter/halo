#!/usr/bin/env python3
"""A local data file loads without the Hub request ``datasets`` sends to count a packaged builder's use, and the
setting that request reads is back as it was afterwards."""

import datasets.config
import datasets.load
import pytest
from datasets import Dataset

from halo.data.sources.loading import load_dataset_from_source


@pytest.mark.cpu
@pytest.mark.parametrize("suffix", ["parquet", "jsonl"])
def test_a_local_data_file_loads_without_counting_its_builder(tmp_path, monkeypatch, suffix):
    counted = []
    monkeypatch.setattr(datasets.config, "HF_UPDATE_DOWNLOAD_COUNTS", True)
    monkeypatch.setattr(datasets.config, "HF_HUB_OFFLINE", False)
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "cache"))
    path = tmp_path / f"rows.{suffix}"
    rows = Dataset.from_dict({"text": ["alpha", "beta"]})
    rows.to_parquet(path) if suffix == "parquet" else rows.to_json(path)

    def count_when_enabled(name):
        if datasets.config.HF_UPDATE_DOWNLOAD_COUNTS:
            counted.append(name)

    monkeypatch.setattr(datasets.load, "increase_load_count", count_when_enabled)
    loaded = load_dataset_from_source(str(path))

    assert loaded["train"]["text"] == ["alpha", "beta"]
    assert counted == []
    assert datasets.config.HF_UPDATE_DOWNLOAD_COUNTS is True


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
