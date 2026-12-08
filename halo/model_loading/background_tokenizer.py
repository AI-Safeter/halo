"""A tokenizer that loads on a background thread, so the offline bake reads its input dataset meanwhile: a stand-in
that waits for the load on first use and then behaves as the loaded tokenizer."""

from __future__ import annotations

import os
import threading
import weakref
from collections.abc import Callable
from concurrent.futures import Future
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_LOAD_SLOTS = ("_load",)

# Every load not yet finished, so a fork waits for them: a child forked mid-load would hold its locks forever.
_unfinished_loads: weakref.WeakSet[Future] = weakref.WeakSet()
# Set on a loader thread, whose own fork must not wait for the load it is running.
_loader_thread = threading.local()


def _wait_for_unfinished_loads() -> None:
    if getattr(_loader_thread, "loading", False):
        return
    for load in list(_unfinished_loads):
        load.exception()


os.register_at_fork(before=_wait_for_unfinished_loads)


class BackgroundLoadedTokenizer:
    """``load()`` run on a daemon thread. Any use waits for it and goes to the tokenizer it returned, or raises what it
    raised; ``__class__`` reports the loaded type so ``isinstance`` checks behave, and pickling writes the tokenizer
    itself. :func:`resolve_loaded_tokenizer` gives the tokenizer."""

    def __init__(self, load: Callable[[], PreTrainedTokenizerBase]) -> None:
        future: Future = Future()

        def run() -> None:
            _loader_thread.loading = True
            try:
                future.set_result(load())
            except BaseException as exc:
                future.set_exception(exc)
            finally:
                _unfinished_loads.discard(future)

        object.__setattr__(self, "_load", future)
        _unfinished_loads.add(future)
        threading.Thread(target=run, name="tokenizer-load", daemon=True).start()

    def loaded(self) -> PreTrainedTokenizerBase:
        """The tokenizer, once loaded; raises what the load raised."""
        return self._load.result()

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        return type(self.loaded())

    def __getattr__(self, name: str) -> Any:
        if name in _LOAD_SLOTS:
            raise AttributeError(name)
        return getattr(self.loaded(), name)

    def __setattr__(self, name: str, value: Any) -> None:
        setattr(self.loaded(), name, value)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return self.loaded()(*args, **kwargs)

    def __len__(self) -> int:
        return len(self.loaded())

    def __repr__(self) -> str:
        return repr(self.loaded())

    def __reduce_ex__(self, protocol: int):
        return self.loaded().__reduce_ex__(protocol)


def resolve_loaded_tokenizer(tokenizer: Any) -> Any:
    """``tokenizer``, or the one a :class:`BackgroundLoadedTokenizer` loaded, once it has."""
    # type(), not isinstance(): the stand-in reports the loaded tokenizer's class.
    return tokenizer.loaded() if type(tokenizer) is BackgroundLoadedTokenizer else tokenizer
