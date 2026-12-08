# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): gemma4-26b-a4b-tokenization-cpu16
- Best-use tracks: none
- Team lead: @AI-Safeter
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

The raw-text bake encoded one row per map call, returned Python lists, and then filtered the split in a second worker pool. For a plain string column it now encodes each Arrow batch and writes two flat buffers per batch, leaving the rejected rows out in the same map (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`).

Where the gigatoken extra that Halo already ships is installed, as in the Halo image, the batch is encoded by gigatoken's Rust batch encoder (`halo/model_loading/tokenizer_backend.py`). It is taken only after its ids match the HF tokenizer's on the backend probes and on every added token inside words and in each Unicode normal form; a tokenizer gigatoken cannot load, one that differs, or one with a `single_word` added token keeps the HF encode. Gemma 4's tokenizer keeps each document as one pre-token, which gigatoken encodes about 7 times faster on one core.

The map's rows are shared among its workers by text bytes rather than by row count, and map workers started by fork inherit the map callable where each of them unpickled the tokenizer before (`halo/data/pipeline/coordinated_map.py`). The map cache key hashes the tokenizer's state without parsing and re-serializing it (`halo/data/pipeline/map_cache_key.py`). The tokenizer loads on a background thread while the input loads, so the HF tokenizer's load and the Parquet read overlap inside the clocked bake. Its first use waits for it, and a fork waits for an unfinished load (`halo/model_loading/background_tokenizer.py`). It loads with the cyclic garbage collector held off (`halo/data/preprocessed/prepare_dataset_tool.py`). The map's cache key hashes the serialization gigatoken's encoder was built from, so the tokenizer is serialized once. A local data file loads without the Hub request `datasets` sends to count a builder's use (`halo/data/sources/loading.py`). Token ids, row order and column types are unchanged; `tests/cpu/data/test_text_table_processor.py` holds the batch forms to the row forms and gigatoken's ids to the HF tokenizer's.

## Result

Reference row `gemma4-26b-a4b-tokenization-cpu16`, CPU only, 16 map workers on CPUs 0-15, 3 interleaved repeats per side, base `85b2d5569cf63d621ebe72243f0675e353854675`, head `dca290b4`: 2,446,372.1 text-tokens/s without the change and 16,761,356.9 with it, a gain of 6.8515. The checks `inputs`, `batch_digests`, `cold_launches` and `whole_launch` passed on every repeat. From launch to exit the head's median saves 36.3 seconds and its clock 36.1, so no work left the clock.

- whole sample: 2,446,372.1 → 16,761,356.9 text-tokens/s

Measured outside the Halo image, in a Python 3.12 environment built from `uv.lock` with the gigatoken extra the image installs (gigatoken 0.9.0, awkward 2.12.0), installed for both sides, on a shared host whose other jobs ran throughout; the point's noise margin was 36.1%, set by the base's launches (37.0 to 45.1 seconds). A second run of the same head and base with 5 repeats per side read 6.437 (noise margin 54.3%). The run's files are in `competition/artifacts/opt-gemma/run-dca290b4`, with the host's home, virtual environment and scratch paths replaced by `$HF_HOME`, `$VENV` and `$SCRATCH`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

No GPU is used: 16 CPUs, about 2 minutes. The node's GPUs were H100.

## What it builds on

- [gigatoken](https://github.com/marcelroed/gigatoken) 0.9.0, the Rust BPE encoder the raw-text bake calls; it was already an optional extra of Halo and is installed in the Halo image.
- [benzaid32's opt-gemma entry](https://github.com/benzaid32/halo/tree/opt-gemma), an earlier entry on this row that also encodes with gigatoken. None of its code is used here.

## Limits

Only the raw-text bake of a plain string column of an unformatted dataset on the `hf` tokenizer backend takes the batch path; chat and VLM rows, slow tokenizers, the gigatoken backend, formatted datasets and other column types keep the row path. gigatoken encodes only where the extra is installed, and its ids are checked on probes, not on every document; on this row they matched on all 100,000 sample rows and on over 30,000 random edge strings built from every added token. Workers inherit the callable only under the fork start method. The tokenizer now loads beside the Parquet load. Neither load is faster in itself, and a load from the Hub still sends its count request. A bad tokenizer path fails once the input has loaded. The kit's `load_s` no longer covers the tokenizer load; `tokenize_s` still clocks it. Not measured in the Halo image at the final commit, on an idle host, or on other tokenizers' rows.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AI-Safeter, 2026-12-04
