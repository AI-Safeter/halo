#!/usr/bin/env python
"""``BackgroundLoadedTokenizer`` (halo/model_loading/background_tokenizer.py): the load runs beside the caller, any use
waits for it and acts on the loaded tokenizer, a failed load raises at use, and a fork waits for an unfinished load."""

import os
import pickle
import threading
import time

import pytest
from transformers import PreTrainedTokenizerFast

from halo.data.preprocessed import prepare_dataset_tool
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.model_loading.background_tokenizer import BackgroundLoadedTokenizer, resolve_loaded_tokenizer
from tests.common.tiny_models import word_level_tokenizer


def _held_load(release: threading.Event, tokenizer=None):
    def load():
        if not release.wait(timeout=30):
            raise TimeoutError("the test never released the load")
        return tokenizer if tokenizer is not None else word_level_tokenizer()

    return load


def test_the_load_runs_beside_the_caller_and_every_use_acts_on_the_loaded_tokenizer():
    release = threading.Event()
    loaded = word_level_tokenizer()
    stand_in = BackgroundLoadedTokenizer(_held_load(release, loaded))
    # Returned while the load is still held: the caller goes on meanwhile.
    assert not stand_in._load.done()
    threading.Timer(0.2, release.set).start()

    assert isinstance(stand_in, PreTrainedTokenizerFast)
    assert len(stand_in) == len(loaded)
    assert stand_in("hello world")["input_ids"] == loaded("hello world")["input_ids"]
    stand_in.model_max_length = 77
    assert loaded.model_max_length == 77
    assert resolve_loaded_tokenizer(stand_in) is loaded
    assert resolve_loaded_tokenizer(loaded) is loaded
    # Round-trips the test's own tokenizer: pickling is how map workers receive it.
    restored = pickle.loads(pickle.dumps(stand_in))
    assert (
        type(restored) is type(loaded) and restored("hello world")["input_ids"] == loaded("hello world")["input_ids"]
    )


def test_a_failed_load_raises_at_use():
    def load():
        raise OSError("no tokenizer.json")

    stand_in = BackgroundLoadedTokenizer(load)
    with pytest.raises(OSError, match="no tokenizer.json"):
        len(stand_in)
    with pytest.raises(OSError, match="no tokenizer.json"):
        resolve_loaded_tokenizer(stand_in)


def test_a_fork_waits_for_an_unfinished_load():
    release = threading.Event()
    stand_in = BackgroundLoadedTokenizer(_held_load(release))
    threading.Timer(0.3, release.set).start()
    began = time.monotonic()
    pid = os.fork()
    if pid == 0:
        os._exit(0)
    os.waitpid(pid, 0)
    assert stand_in._load.done(), "the fork went ahead with the load still running"
    assert time.monotonic() - began >= 0.25


def test_load_tokenizer_applies_the_overrides_off_the_calling_thread(monkeypatch):
    threads = []

    def from_pretrained(*args, **kwargs):
        threads.append(threading.current_thread())
        return word_level_tokenizer()

    monkeypatch.setattr(prepare_dataset_tool.AutoTokenizer, "from_pretrained", from_pretrained)
    config = PreprocessingConfig(model_name_or_path="fake/model", mode="text", pad_token="[UNK]")
    tokenizer = resolve_loaded_tokenizer(prepare_dataset_tool.load_tokenizer(config))
    assert threads and threads[0] is not threading.current_thread()
    assert tokenizer.pad_token == "[UNK]"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
