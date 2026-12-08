"""Pluggable text→ids backend for dataset tokenization: ``hf`` (default), or ``gigatoken`` (optional extra), a proxy
encoding through gigatoken's Rust encoder after verifying on a probe set that both produce identical ids, and the raw
text encoder, which takes the proxy wherever it gives the HF tokenizer's ids (:func:`resolve_text_encoder`)."""

from __future__ import annotations

import logging
import unicodedata
from typing import TYPE_CHECKING, Any, Literal, get_args

import multiprocess
import numpy as np

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer

try:
    import awkward as ak
    import gigatoken
except ImportError:
    ak = gigatoken = None

logger = logging.getLogger(__name__)

TokenizerBackend = Literal["hf", "gigatoken"]
TOKENIZER_BACKENDS: tuple[str, ...] = get_args(TokenizerBackend)

_PROBE_TEXTS = (
    "The quick brown fox jumps over the lazy dog. 12345",
    "Ünïcodé — em—dashes… “quotes” and emoji 🚀🔥",
    "def f(x):\n\treturn x * 2  # comment\n\n\n   trailing   spaces   ",
)
# Cap the special-token join probe (a tokenizer can declare hundreds of specials).
_MAX_SPECIAL_TOKEN_PROBES = 8
# Shorter than every probe, so the comparison truncates; production paths encode with truncation=True.
_TRUNCATION_PROBE_LENGTH = 4


_PROXY_SLOTS = ("_wrapped", "_native", "_compat", "_plain_source")


def _rebuild_proxy(tokenizer: Any) -> GigatokenTokenizerProxy:
    """Unpickle hook: recreate the proxy with the Rust tokenizer dropped (rebuilt lazily)."""
    proxy = GigatokenTokenizerProxy.__new__(GigatokenTokenizerProxy)
    object.__setattr__(proxy, "_wrapped", tokenizer)
    object.__setattr__(proxy, "_native", None)
    object.__setattr__(proxy, "_compat", None)
    object.__setattr__(proxy, "_plain_source", None)
    return proxy


class GigatokenTokenizerProxy:
    """Stand-in for an HF tokenizer encoding via gigatoken: ``__call__`` through gigatoken's HF-compatible adapter,
    :meth:`encode_texts` through its batch encode. ``__class__`` reports the wrapped type so ``isinstance`` checks
    behave. The Rust tokenizer is dropped on pickling and rebuilt lazily in map workers."""

    def __init__(self, tokenizer: PreTrainedTokenizer) -> None:
        if gigatoken is None:
            raise ImportError(
                "tokenizer_backend='gigatoken' requires the gigatoken package. "
                "Install the extra: uv pip install 'halo[gigatoken]'."
            )
        backend = getattr(tokenizer, "backend_tokenizer", None)
        plain = backend is not None and backend.truncation is None and backend.padding is None
        native = gigatoken.Tokenizer(tokenizer)
        source = getattr(native, "_hf_json", None)
        object.__setattr__(self, "_wrapped", tokenizer)
        object.__setattr__(self, "_native", native)
        object.__setattr__(self, "_compat", None)
        object.__setattr__(self, "_plain_source", source if plain and isinstance(source, str) else None)

    def __call__(self, text: Any = None, **kwargs: Any) -> Any:
        if self._compat is None:
            object.__setattr__(self, "_compat", self._built_native().as_hf())
        return self._compat(text, **kwargs)

    def encode_texts(self, texts: list[str]) -> list[np.ndarray]:
        """Each text's ids, with no special tokens added and none cut, by gigatoken's batch encode: views into one flat
        buffer, so no id becomes a Python int. A map worker encodes on its own thread alone."""
        if not texts:
            return []
        # gigatoken spots a worker of the stdlib's multiprocessing, not of multiprocess, which runs Halo's maps.
        rows = self._built_native().encode_batch(texts, parallel=multiprocess.parent_process() is None)
        ends = np.cumsum(np.asarray(ak.num(rows)))
        return np.split(ak.to_numpy(ak.flatten(rows)), ends[:-1])

    def serialized_backend(self) -> str | None:
        """The fast backend's ``to_str()`` the encoder was built from, where the backend had neither truncation nor
        padding set then and has neither now (``to_str()`` carries both), else None: spares a reader its own
        serialization, which takes about as long as the build's."""
        backend = getattr(self._wrapped, "backend_tokenizer", None)
        if backend is None or backend.truncation is not None or backend.padding is not None:
            return None
        return self._plain_source

    def _built_native(self) -> Any:
        if self._native is None:
            object.__setattr__(self, "_native", gigatoken.Tokenizer(self._wrapped))
        return self._native

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self._wrapped)

    def __getattr__(self, name: str) -> Any:
        if name in _PROXY_SLOTS:
            raise AttributeError(name)
        return getattr(self._wrapped, name)

    def __setattr__(self, name: str, value: Any) -> None:
        if name in _PROXY_SLOTS:
            object.__setattr__(self, name, value)
        else:
            setattr(self._wrapped, name, value)

    def __len__(self) -> int:
        return len(self._wrapped)

    def __reduce__(self):
        return (_rebuild_proxy, (self._wrapped,))


def _equivalence_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    probes = list(_PROBE_TEXTS)
    special_tokens = [tok for tok in tokenizer.all_special_tokens if isinstance(tok, str)]
    if special_tokens:
        probes.append(" text between ".join(special_tokens[:_MAX_SPECIAL_TOKEN_PROBES]))
    if getattr(tokenizer, "chat_template", None):
        try:
            probes.append(
                tokenizer.apply_chat_template(
                    [
                        {"role": "user", "content": "backend probe?"},
                        {"role": "assistant", "content": "backend probe."},
                    ],
                    tokenize=False,
                )
            )
        except Exception as exc:  # a template needing extra kwargs is not a backend defect
            logger.debug("Skipping chat-template equivalence probe (render failed: %s)", exc)
    return probes


def _verify_backend_equivalence(tokenizer: PreTrainedTokenizer, proxy: GigatokenTokenizerProxy) -> None:
    """Raise if the proxy and the HF tokenizer disagree on any probe's token IDs, untruncated or truncated."""
    for text in _equivalence_probes(tokenizer):
        for add_special_tokens in (False, True):
            for extra in ({}, {"truncation": True, "max_length": _TRUNCATION_PROBE_LENGTH}):
                expected = tokenizer(text, add_special_tokens=add_special_tokens, **extra)["input_ids"]
                actual = list(proxy(text, add_special_tokens=add_special_tokens, **extra)["input_ids"])
                if expected != actual:
                    raise ValueError(
                        f"gigatoken backend diverges from the HF tokenizer "
                        f"({tokenizer.name_or_path}) on probe {text[:60]!r} "
                        f"(add_special_tokens={add_special_tokens}, {extra or 'untruncated'}): "
                        f"{expected[:10]}... != {actual[:10]}... "
                        f"This tokenizer is not gigatoken-compatible; use tokenizer_backend='hf'."
                    )


def resolve_tokenizer_backend(tokenizer: PreTrainedTokenizer, backend: str) -> PreTrainedTokenizer:
    """Return the tokenizer to encode with under ``backend`` ("hf" passes through)."""
    if backend == "hf":
        return tokenizer
    if backend != "gigatoken":
        raise ValueError(f"Unknown tokenizer_backend {backend!r}; expected one of {TOKENIZER_BACKENDS}.")
    # type(), not isinstance(): the proxy spoofs __class__ to the wrapped type.
    if type(tokenizer) is GigatokenTokenizerProxy:
        return tokenizer
    proxy = GigatokenTokenizerProxy(tokenizer)
    _verify_backend_equivalence(tokenizer, proxy)
    logger.info("Tokenizing with the gigatoken backend (IDs verified against %s).", tokenizer.name_or_path)
    return proxy


def _added_token_probes(tokenizer: PreTrainedTokenizer) -> list[str]:
    """Every added token between word characters, as written and in each Unicode normal form: where the encoders could
    part, on a token matched inside a word or one a normalizer rewrites before matching."""
    texts = [f"x{token.content}y" for token in tokenizer.added_tokens_decoder.values()]
    return texts + [unicodedata.normalize(form, text) for form in ("NFC", "NFD", "NFKC", "NFKD") for text in texts]


def resolve_text_encoder(tokenizer: PreTrainedTokenizer) -> PreTrainedTokenizer:
    """The tokenizer to encode raw text with: a gigatoken proxy where the extra is installed and its batch encode gives
    ``tokenizer(texts, add_special_tokens=False, truncation=False)``'s ids on every probe, else ``tokenizer``.
    gigatoken encodes a long document several times faster."""
    if gigatoken is None:
        return tokenizer
    # gigatoken matches an added token anywhere; HF matches a single_word one as a whole word only.
    if any(token.single_word for token in tokenizer.added_tokens_decoder.values()):
        logger.info("Encoding raw text with %s: it has a single_word added token.", tokenizer.name_or_path)
        return tokenizer
    try:
        proxy = GigatokenTokenizerProxy(tokenizer)
    # A tokenizer gigatoken cannot represent: its loader raises ValueError or TypeError, its Rust parser RuntimeError.
    except (ValueError, TypeError, RuntimeError) as exc:
        logger.info("Encoding raw text with %s: gigatoken cannot load it (%s).", tokenizer.name_or_path, exc)
        return tokenizer
    probes = _equivalence_probes(tokenizer) + _added_token_probes(tokenizer)
    expected = tokenizer(probes, add_special_tokens=False, truncation=False)["input_ids"]
    if [list(ids) for ids in proxy.encode_texts(probes)] != expected:
        logger.info("Encoding raw text with %s: gigatoken's ids differ on a probe.", tokenizer.name_or_path)
        return tokenizer
    logger.info("Encoding raw text with gigatoken's encoder (ids verified against %s).", tokenizer.name_or_path)
    return proxy


def install_processor_backend(processor: Any, backend: str) -> Any:
    """Install the ``backend`` tokenizer as ``processor.tokenizer`` on a VLM processor, which tokenizes internally."""
    if backend == "hf":
        return processor
    tokenizer = getattr(processor, "tokenizer", None)
    if tokenizer is None:
        raise ValueError(f"tokenizer_backend={backend!r} requires a processor with a .tokenizer attribute.")
    processor.tokenizer = resolve_tokenizer_backend(tokenizer, backend)
    return processor
