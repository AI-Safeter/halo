#!/usr/bin/env python
"""The Arrow batch forms of the raw-text bake give what the row forms give: :func:`build_text_table_processor`
against :func:`build_text_row_processor`, :func:`are_valid_token_rows` against :func:`is_valid_example`, and a map
whose fork-started workers inherit the callable against one that pickles it."""

import pickle

import pyarrow as pa
import pytest
from datasets import Dataset
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import _PickledOnceCallable
from halo.data.pipeline.map_cache_key import _tokenizer_content_sig
from halo.data.pipeline.rejected_rows import are_valid_token_rows, is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor, build_text_table_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset

_WORDS = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta"]
_TEXTS = [
    "alpha beta gamma",
    "",
    None,
    " ".join(_WORDS * 5),
    "unknown words only",
    "zeta",
    " ".join(_WORDS),
]


@pytest.fixture(autouse=True)
def _isolated_datasets_cache(tmp_path, monkeypatch):
    """A fresh coordinated-op cache: a stale hit would skip the map under test."""
    monkeypatch.setenv("HF_DATASETS_CACHE", str(tmp_path / "hf_datasets"))


def _fast_tokenizer(eos_token: str | None = "<eos>") -> PreTrainedTokenizerFast:
    vocab = {"<unk>": 0, "<eos>": 1, **{word: index + 2 for index, word in enumerate(_WORDS)}}
    backend = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
    backend.pre_tokenizer = Whitespace()
    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>", eos_token=eos_token)


def _rows(table: pa.Table) -> list[dict]:
    return table.to_pylist()


@pytest.mark.cpu
@pytest.mark.parametrize("append_eos", [True, False])
@pytest.mark.parametrize("truncate", [True, False])
@pytest.mark.parametrize("max_length", [1, 4, 64])
@pytest.mark.parametrize("eos_token", ["<eos>", None])
@pytest.mark.parametrize("text_type", [pa.string(), pa.large_string()])
def test_table_processor_matches_the_row_processor(append_eos, truncate, max_length, eos_token, text_type):
    tokenizer = _fast_tokenizer(eos_token)
    knobs = {"max_length": max_length, "append_eos": append_eos, "truncate": truncate}
    process_row = build_text_row_processor(tokenizer, **knobs)
    process_table = build_text_table_processor(tokenizer, **knobs)

    table = process_table(pa.table({"text": pa.array(_TEXTS, type=text_type), "id": list(range(len(_TEXTS)))}))

    by_rows = [process_row({"text": text}) for text in _TEXTS]
    assert _rows(table) == by_rows
    kept = build_text_table_processor(tokenizer, **knobs, drop_rejected=True)(pa.table({"text": _TEXTS}))
    assert _rows(kept) == [row for row in by_rows if is_valid_example(row)]
    assert kept.schema == table.schema
    assert table.schema.field("input_ids").type == pa.list_(pa.int32())
    assert table.schema.field("attention_mask").type == pa.list_(pa.int8())


@pytest.mark.cpu
def test_table_processor_rejects_a_non_string_column_row_by_row_and_takes_an_empty_batch():
    process_table = build_text_table_processor(_fast_tokenizer(), max_length=8)

    assert _rows(process_table(pa.table({"text": [3, 4]}))) == [{"input_ids": [0], "attention_mask": [0]}] * 2
    assert process_table(pa.table({"text": pa.array([], type=pa.string())})).num_rows == 0


@pytest.mark.cpu
def test_no_table_processor_where_the_backend_would_not_encode_as_the_row_call_does():
    """A slow tokenizer has no backend, and a backend that truncates or pads does so in a bare backend call, where
    the row processor's ``tokenizer(...)`` call switches both off."""
    truncating, padding = _fast_tokenizer(), _fast_tokenizer()
    truncating.backend_tokenizer.enable_truncation(max_length=2)
    padding.backend_tokenizer.enable_padding(length=8)

    class _SlowTokenizer:
        is_fast = False
        eos_token_id = 1

    for tokenizer in (truncating, padding, _SlowTokenizer()):
        assert build_text_table_processor(tokenizer, max_length=8) is None


@pytest.mark.cpu
def test_arrow_predicate_matches_the_row_predicate():
    rows = [
        {"input_ids": [5, 6], "attention_mask": [1, 1]},
        {"input_ids": [0], "attention_mask": [0]},
        {"input_ids": [], "attention_mask": []},
        {"input_ids": None, "attention_mask": [1]},
        {"input_ids": [5], "attention_mask": None},
        {"input_ids": [5, 6, 7], "attention_mask": [0, 0, 1]},
    ]
    table = pa.Table.from_pylist(
        rows, schema=pa.schema({"input_ids": pa.list_(pa.int32()), "attention_mask": pa.list_(pa.int8())})
    )

    assert are_valid_token_rows(table).to_pylist() == [is_valid_example(row) for row in rows]
    assert are_valid_token_rows(table.slice(1, 4)).to_pylist() == [is_valid_example(row) for row in rows[1:5]]
    assert are_valid_token_rows(table.select(["input_ids"])).to_pylist() == [
        is_valid_example({"input_ids": row["input_ids"]}) for row in rows
    ]


@pytest.mark.cpu
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_dataset_gives_the_same_split_by_batches_and_by_rows(pack_sequences, num_proc, monkeypatch):
    dataset = Dataset.from_dict({"text": _TEXTS * 40, "labels": list(range(len(_TEXTS) * 40))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=6, num_proc=num_proc, pack_sequences=pack_sequences
    )

    by_batches = tokenize_dataset(dataset, _fast_tokenizer(), config)
    monkeypatch.setattr(tokenization, "build_text_table_processor", lambda **knobs: None)
    by_rows = tokenize_dataset(dataset, _fast_tokenizer(), config)

    assert by_batches.features == by_rows.features
    assert by_batches.to_dict() == by_rows.to_dict()
    assert len(by_batches) == 5 * 40 and by_batches.format["type"] is None


def _double(value: int) -> int:
    return 2 * value


@pytest.mark.cpu
def test_forked_workers_inherit_the_callable_and_other_workers_unpickle_it(monkeypatch):
    inherited = _PickledOnceCallable(_double, None, "cache-a.arrow")
    task = pickle.dumps(inherited)
    assert b"_double" not in task
    assert pickle.loads(task) is _double

    inherited.release()
    assert "cache-a.arrow" not in coordinated_map_module._inherited_map_callables
    assert pickle.loads(pickle.dumps(inherited))(4) == 8

    monkeypatch.setenv("TOKENIZERS_PARALLELISM", "true")
    pickled = _PickledOnceCallable(_double, None, "cache-b.arrow")
    assert "cache-b.arrow" not in coordinated_map_module._inherited_map_callables
    assert pickle.loads(pickle.dumps(pickled))(4) == 8


@pytest.mark.cpu
def test_content_signature_ignores_per_call_state_and_leaves_it_as_it_was():
    tokenizer = _fast_tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    pristine = _tokenizer_content_sig(tokenizer)
    assert pristine and pristine != _tokenizer_content_sig(_fast_tokenizer(eos_token=None))

    tokenizer("alpha beta gamma", truncation=True, max_length=2, padding="max_length")
    backend = tokenizer.backend_tokenizer
    truncation, padding = dict(backend.truncation), dict(backend.padding)

    assert _tokenizer_content_sig(tokenizer) == pristine
    assert (backend.truncation, backend.padding) == (truncation, padding)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
