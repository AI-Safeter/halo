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

The raw-text bake encoded one row per map call, returned Python lists, and then filtered the split in a second worker pool. For a plain string column it now encodes each Arrow batch with the tokenizer's fast backend and writes two flat buffers per batch, leaving the rejected rows out in the same map (`halo/data/pipeline/text_rows.py`, `halo/data/preprocessed/tokenization.py`). The map's rows are shared among its workers by text bytes rather than by row count, so no worker gets the longest share. Map workers started by fork inherit the map callable where each of them unpickled the tokenizer before (`halo/data/pipeline/coordinated_map.py`). The map cache key hashes the tokenizer's state without parsing and re-serializing it (`halo/data/pipeline/map_cache_key.py`). A local data file loads without the Hub request `datasets` sends to count a builder's use (`halo/data/sources/loading.py`). Token ids, row order and column types are unchanged; `tests/cpu/data/test_text_table_processor.py` holds the batch forms to the row forms.

## Result

Reference row `gemma4-26b-a4b-tokenization-cpu16`, CPU only, 16 map workers on CPUs 0-15, 3 interleaved repeats per side, base `85b2d5569cf63d621ebe72243f0675e353854675`, head `61067522`: 2,719,062.2 text-tokens/s without the change and 5,525,084.3 with it, a gain of 2.0320. The checks `inputs`, `batch_digests`, `cold_launches` and `whole_launch` passed on every repeat.

- whole sample: 2,719,062.2 → 5,525,084.3 text-tokens/s

Measured outside the Halo image, in a Python 3.12 environment built from `uv.lock`, on a shared host whose other jobs ran throughout; the point's noise margin was 5.2%. The run's files are in `competition/artifacts/opt-gemma/run-61067522`, with the host's home, virtual environment and scratch paths replaced by `$HF_HOME`, `$VENV` and `$SCRATCH`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure gemma4-26b-a4b-tokenization-cpu16
```

No GPU is used: 16 CPUs, about 2 minutes. The node's GPUs were H100.

## What it builds on

nothing

## Limits

Only the raw-text bake of a plain string column of an unformatted dataset on the `hf` tokenizer backend takes the batch path; chat and VLM rows, slow tokenizers, the gigatoken backend, formatted datasets and other column types keep the row path. Workers inherit the callable only under the fork start method. The tokenizer load and the Parquet decode of the sample are unchanged; a load from the Hub still sends its count request. Not measured in the Halo image at the final commit, on an idle host, or on other tokenizers' rows.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @AI-Safeter, 2026-12-04
