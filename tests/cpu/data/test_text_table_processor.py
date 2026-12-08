#!/usr/bin/env python
"""The Arrow batch forms of the raw-text bake give what the row forms give: :func:`build_text_table_processor`
against :func:`build_text_row_processor`, :func:`are_valid_token_rows` against :func:`is_valid_example`, a map whose
fork-started workers inherit the callable against one that pickles it, and gigatoken's encode against the HF
tokenizer's."""

import pickle
import types

import numpy as np
import pyarrow as pa
import pytest
from datasets import Dataset, Features, Json, Value
from tokenizers import AddedToken, Tokenizer
from tokenizers.decoders import ByteLevel as ByteLevelDecoder
from tokenizers.models import BPE, WordLevel
from tokenizers.normalizers import NFC
from tokenizers.pre_tokenizers import ByteLevel, Whitespace
from tokenizers.trainers import BpeTrainer
from transformers import PreTrainedTokenizerFast

from halo.data.pipeline import coordinated_map as coordinated_map_module
from halo.data.pipeline.coordinated_map import _PickledOnceCallable, _weighted_cuts
from halo.data.pipeline.map_cache_key import _leaf_tokenizer_identity, _tokenizer_content_sig
from halo.data.pipeline.rejected_rows import is_valid_example
from halo.data.pipeline.text_rows import build_text_row_processor, build_text_table_processor
from halo.data.preprocessed import tokenization
from halo.data.preprocessed.metadata import PreprocessingConfig
from halo.data.preprocessed.tokenization import tokenize_dataset
from halo.model_loading import tokenizer_backend
from halo.model_loading.tokenizer_backend import GigatokenTokenizerProxy, resolve_text_encoder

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
@pytest.mark.parametrize("max_length", [-1, 0, 1, 4, 64])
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
def test_table_processor_encodes_as_the_row_call_does_whatever_state_the_backend_is_left_in():
    """The row processor's ``tokenizer(...)`` call resets the backend's truncation, padding and special-token
    splitting on every row; a bare backend call would encode under whatever an earlier call left there."""
    tokenizer = _fast_tokenizer()
    tokenizer.pad_token = tokenizer.eos_token
    process_row = build_text_row_processor(tokenizer, max_length=64)
    process_table = build_text_table_processor(tokenizer, max_length=64)
    table = pa.table({"text": ["alpha beta gamma delta", "alpha <eos> beta"]})
    expected = [process_row({"text": text}) for text in table.column("text").to_pylist()]

    tokenizer("alpha beta gamma", truncation=True, max_length=2, padding="max_length")
    assert _rows(process_table(table)) == expected

    tokenizer.split_special_tokens = True
    split = [process_row({"text": text}) for text in table.column("text").to_pylist()]
    assert split != expected, "the probe needs a text whose ids move with split_special_tokens"
    assert _rows(process_table(table)) == split


@pytest.mark.cpu
def test_no_table_processor_for_a_slow_tokenizer():
    class _SlowTokenizer:
        is_fast = False
        eos_token_id = 1

    assert build_text_table_processor(_SlowTokenizer(), max_length=8) is None


def _text_config(**knobs) -> PreprocessingConfig:
    return PreprocessingConfig(**{"model_name_or_path": "fake/model", "mode": "text", "max_length": 8, **knobs})


@pytest.mark.cpu
@pytest.mark.parametrize(
    "dataset",
    [
        Dataset.from_dict({"text": ["alpha", "beta"]}).with_format("numpy"),
        Dataset.from_dict({"text": ["alpha", "beta"]}).with_transform(lambda batch: batch),
        Dataset.from_dict({"text": ["alpha beta", "", {"k": 1}]}, features=Features({"text": Json()})),
        Dataset.from_dict({"text": ["alpha"], "input_ids": ["s"], "attention_mask": [1.5]}),
        Dataset.from_dict({"text": [3, 4]}),
        Dataset.from_dict({"txt": ["alpha"]}),
    ],
    ids=["numpy-format", "transform", "json-text", "source-token-columns", "integer-text", "no-text-column"],
)
def test_only_rows_will_do_where_a_batch_would_not_read_what_the_rows_read(dataset):
    assert tokenization._text_table_processor(_text_config(), _fast_tokenizer(), dataset) is None


@pytest.mark.cpu
def test_batches_bake_plain_and_large_strings_on_the_hf_backend_alone():
    plain = Dataset.from_dict({"text": ["alpha"], "id": [1]})
    large = plain.cast(Features({"text": Value("large_string"), "id": Value("int64")}))

    for dataset in (plain, large):
        assert tokenization._text_table_processor(_text_config(), _fast_tokenizer(), dataset) is not None
    assert (
        tokenization._text_table_processor(_text_config(tokenizer_backend="gigatoken"), _fast_tokenizer(), plain)
        is None
    )
    assert tokenization._text_table_processor(_text_config(mode="chat"), _fast_tokenizer(), plain) is None


@pytest.mark.cpu
@pytest.mark.parametrize("pack_sequences", [True, False])
@pytest.mark.parametrize("num_proc", [1, 2])
def test_tokenize_dataset_gives_the_same_split_by_batches_and_by_rows(pack_sequences, num_proc, monkeypatch):
    dataset = Dataset.from_dict({"text": _TEXTS * 40, "labels": list(range(len(_TEXTS) * 40))})
    config = PreprocessingConfig(
        model_name_or_path="fake/model", mode="text", max_length=6, num_proc=num_proc, pack_sequences=pack_sequences
    )

    # Ranges of a few rows, so the batch map takes many calls and, at two workers, both of them.
    monkeypatch.setattr(tokenization, "_TEXT_BYTES_PER_RANGE", 64)
    by_batches = tokenize_dataset(dataset, _fast_tokenizer(), config)
    monkeypatch.setattr(tokenization, "build_text_table_processor", lambda **knobs: None)
    by_rows = tokenize_dataset(dataset, _fast_tokenizer(), config)

    assert by_batches.features == by_rows.features
    assert by_batches.to_dict() == by_rows.to_dict()
    assert len(by_batches) == 5 * 40 and by_batches.format["type"] is None


@pytest.mark.cpu
def test_weighted_cuts_end_each_range_at_the_row_that_fills_it():
    weights = np.array([1] * 90 + [40] * 10 + [500] + [3] * 50)
    cuts = _weighted_cuts(weights, 20)
    shares = np.add.reduceat(weights, cuts[:-1])

    assert cuts[0] == 0 and cuts[-1] == len(weights) and (np.diff(cuts) > 0).all()
    assert (shares - weights[cuts[1:] - 1] < 20).all()
    # The first ninety rows weigh 90: four ranges of twenty rows and the rest. The row of 500 is a range alone.
    assert cuts[:5].tolist() == [0, 20, 40, 60, 80] and shares.max() == 500
    assert _weighted_cuts(np.array([], dtype=np.int64), 20).tolist() == [0]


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

    monkeypatch.setattr(coordinated_map_module.multiprocess, "get_start_method", lambda: "spawn")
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


class _ListsAsAwkward:
    """The three ``awkward`` calls :meth:`GigatokenTokenizerProxy.encode_texts` makes, over a list of id lists."""

    num = staticmethod(lambda rows: [len(row) for row in rows])
    flatten = staticmethod(lambda rows: [token for row in rows for token in row])
    to_numpy = staticmethod(lambda flat: np.asarray(flat, dtype=np.uint32))


def _fake_gigatoken(corrupt=None, fails_to_load=False, encoded=None):
    """A gigatoken whose batch encode is the HF backend's, its ids passed through ``corrupt`` when given; ``encoded``
    collects every text it encodes."""

    class _Tokenizer:
        def __init__(self, hf):
            if fails_to_load:
                raise ValueError("unsupported post_processor type: WordLevel")
            self._backend = hf.backend_tokenizer

        def encode_batch(self, texts, parallel):
            if encoded is not None:
                encoded.extend(texts)
            rows = [encoding.ids for encoding in self._backend.encode_batch(texts, add_special_tokens=False)]
            return [corrupt(row) for row in rows] if corrupt else rows

    return types.SimpleNamespace(Tokenizer=_Tokenizer)


@pytest.mark.cpu
def test_raw_text_encodes_through_gigatoken_only_where_it_loads_and_gives_the_same_ids(monkeypatch):
    monkeypatch.setattr(tokenizer_backend, "ak", _ListsAsAwkward)
    tokenizer = _fast_tokenizer()

    monkeypatch.setattr(tokenizer_backend, "gigatoken", None)
    assert resolve_text_encoder(tokenizer) is tokenizer
    monkeypatch.setattr(tokenizer_backend, "gigatoken", _fake_gigatoken(fails_to_load=True))
    assert resolve_text_encoder(tokenizer) is tokenizer
    # One id off on one probe is enough to keep the HF encode.
    monkeypatch.setattr(
        tokenizer_backend, "gigatoken", _fake_gigatoken(corrupt=lambda ids: ids[:-1] if 1 in ids else ids)
    )
    assert resolve_text_encoder(tokenizer) is tokenizer

    encoded = []
    monkeypatch.setattr(tokenizer_backend, "gigatoken", _fake_gigatoken(encoded=encoded))
    encoder = resolve_text_encoder(tokenizer)
    assert type(encoder) is GigatokenTokenizerProxy
    assert encoder.encode_texts([]) == []
    assert _leaf_tokenizer_identity(encoder) == _leaf_tokenizer_identity(tokenizer), "the same ids, the same cache"
    # The bake's own wiring: the table processor of a raw-text split encodes every text through gigatoken.
    process_table = tokenization._text_table_processor(
        _text_config(max_length=4), tokenizer, Dataset.from_dict({"text": ["alpha"], "id": [1]})
    )
    encoded.clear()
    table = process_table(pa.table({"text": _TEXTS}))
    assert encoded == [text for text in _TEXTS if text]
    by_rows = [build_text_row_processor(tokenizer, max_length=4)({"text": text}) for text in _TEXTS]
    assert _rows(table) == [row for row in by_rows if is_valid_example(row)]


@pytest.mark.cpu
def test_a_single_word_added_token_keeps_the_hf_encode(monkeypatch):
    """HF matches a single_word token only as a whole word, gigatoken inside words too: the probes, which join tokens
    with spaces, would not see it."""
    monkeypatch.setattr(tokenizer_backend, "ak", _ListsAsAwkward)
    monkeypatch.setattr(tokenizer_backend, "gigatoken", _fake_gigatoken())
    tokenizer = _fast_tokenizer()
    assert type(resolve_text_encoder(tokenizer)) is GigatokenTokenizerProxy

    tokenizer.add_tokens([AddedToken("gamma", single_word=True)])
    assert resolve_text_encoder(tokenizer) is tokenizer


@pytest.mark.cpu
def test_gigatoken_bakes_the_hf_ids_of_a_byte_level_bpe():
    """The real package, where installed, on a trained byte-level BPE: edge strings and an added special token."""
    pytest.importorskip("gigatoken")
    backend = Tokenizer(BPE())
    backend.pre_tokenizer = ByteLevel(add_prefix_space=False)
    backend.decoder = ByteLevelDecoder()
    backend.train_from_iterator(
        [" ".join(_WORDS * 3), "über naïve façade 😀 한국어", "tabs\tand\nnewlines  "] * 4,
        BpeTrainer(vocab_size=400, special_tokens=["<eos>"], initial_alphabet=ByteLevel.alphabet()),
    )
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    texts = ["alpha beta<eos>gamma", "", "  \n\t😀 über", "zeta" * 200, "<eos>", "unseen ŋ ℵ words"]

    encoder = resolve_text_encoder(tokenizer)

    assert type(encoder) is GigatokenTokenizerProxy
    expected = tokenizer(texts, add_special_tokens=False, truncation=False)["input_ids"]
    assert [ids.tolist() for ids in encoder.encode_texts(texts)] == expected
    # The cache key hashes the serialization the encoder was built from, which is the backend's own.
    assert encoder.serialized_backend() == tokenizer.backend_tokenizer.to_str()
    assert _tokenizer_content_sig(encoder) == _tokenizer_content_sig(tokenizer)
    # A map worker's copy, which reads the backend again, keys alike.
    assert _tokenizer_content_sig(pickle.loads(pickle.dumps(encoder))) == _tokenizer_content_sig(encoder)
    # Truncation rides in to_str(): with it set, the key reads the backend again, without it.
    tokenizer.backend_tokenizer.enable_truncation(8)
    assert encoder.serialized_backend() is None
    assert _tokenizer_content_sig(encoder) == _tokenizer_content_sig(tokenizer)
    # Built with it set, the encoder's serialization carries it for good.
    built_truncating = GigatokenTokenizerProxy(tokenizer)
    tokenizer.backend_tokenizer.no_truncation()
    assert built_truncating.serialized_backend() is None
    assert resolve_text_encoder(tokenizer).serialized_backend() == tokenizer.backend_tokenizer.to_str()

    # Under an NFC normalizer HF matches an added token written decomposed in its composed form too; gigatoken does not.
    backend.normalizer = NFC()
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=backend, eos_token="<eos>")
    assert type(resolve_text_encoder(tokenizer)) is GigatokenTokenizerProxy
    tokenizer.add_tokens([AddedToken("E\u0301DEC", normalized=True)])
    assert resolve_text_encoder(tokenizer) is tokenizer


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
