"""
Provenance capture and result reproduction.

Every derived quantity in the project -- a receiver function, an H-kappa result, a
stack, a migrated volume -- is written with a ``provenance_id`` pointing at a row that
records the module, the function, the module version, the full parameter dictionary and
a hash of the inputs. Given that row alone, :func:`reproduce` can recompute the result
and report whether it matches.

Why a hash of the inputs and not just the parameters: parameters alone do not pin down
an answer if the data underneath changed. The hash makes a silent change to the inputs
visible as a reproduction mismatch rather than as a number that quietly drifted.

Registering a reproducer
------------------------
Any module that stores results registers a callable for its result ``kind``::

    @register_reproducer("hk")
    def _redo_hk(project, result):
        ...
        return payload_dict

The callable receives the project and the stored result row (including ``params``) and
returns a fresh payload dictionary. :func:`reproduce` compares it with the stored one.

No Streamlit imports.
"""
from __future__ import annotations

import hashlib
import platform
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Mapping, Tuple

import numpy as np

__all__ = [
    "MODULE_VERSION",
    "ProvenanceStamp",
    "hash_inputs",
    "environment_fingerprint",
    "register_reproducer",
    "available_reproducers",
    "reproduce",
    "compare_payloads",
]

#: Bump the minor component when a computation changes in a way that alters results;
#: stored provenance rows keep the version they were written with, so a reproduction
#: attempt across a version change is detectable rather than silent.
MODULE_VERSION: str = "1.0.0"


# ---------------------------------------------------------------------------
# Hashing and environment
# ---------------------------------------------------------------------------


def hash_inputs(*items: Any, length: int = 16) -> str:
    """
    Stable hash of arbitrary inputs: arrays, scalars, strings, mappings, sequences.

    Arrays are hashed by their raw bytes together with shape and dtype, so two arrays
    that merely print the same are distinguished. Mappings are serialised with sorted
    keys so that dictionary ordering never changes the hash.
    """
    digest = hashlib.blake2b(digest_size=length)

    def feed(obj: Any) -> None:
        if isinstance(obj, np.ndarray):
            digest.update(str(obj.dtype).encode())
            digest.update(str(obj.shape).encode())
            digest.update(np.ascontiguousarray(obj).tobytes())
        elif isinstance(obj, Mapping):
            for key in sorted(obj, key=str):
                digest.update(str(key).encode())
                feed(obj[key])
        elif isinstance(obj, (list, tuple)):
            digest.update(f"seq{len(obj)}".encode())
            for element in obj:
                feed(element)
        elif obj is None:
            digest.update(b"\x00none")
        elif isinstance(obj, (bool, int, float, str, bytes)):
            digest.update(repr(obj).encode())
        else:
            digest.update(repr(obj).encode())

    for item in items:
        feed(item)
        digest.update(b"\x1f")           # separator, so (a,b) != (ab,)
    return digest.hexdigest()


def environment_fingerprint() -> Dict[str, str]:
    """Interpreter and key library versions, recorded alongside every computation."""
    versions: Dict[str, str] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "rf_module": MODULE_VERSION,
    }
    for name in ("scipy", "obspy", "pandas"):
        try:
            versions[name] = __import__(name).__version__
        except Exception:                                   # noqa: BLE001
            versions[name] = "absent"
    return versions


@dataclass
class ProvenanceStamp:
    """Everything needed to re-run one computation."""

    module: str
    function: str
    params: Dict[str, Any] = field(default_factory=dict)
    input_hash: str = ""
    version: str = MODULE_VERSION
    environment: Dict[str, str] = field(default_factory=environment_fingerprint)

    def record(self, project: Any) -> int:
        """Write this stamp to the project catalogue and return its id."""
        payload = dict(self.params)
        payload["_environment"] = self.environment
        return int(project.record_provenance(
            module=self.module, function=self.function, version=self.version,
            params=payload, input_hash=self.input_hash,
        ))

    @classmethod
    def for_call(cls, module: str, function: str, params: Mapping[str, Any],
                 *inputs: Any) -> "ProvenanceStamp":
        return cls(module=module, function=function, params=dict(params),
                   input_hash=hash_inputs(*inputs) if inputs else "")


# ---------------------------------------------------------------------------
# Reproduction registry
# ---------------------------------------------------------------------------

_REPRODUCERS: Dict[str, Callable[[Any, Dict[str, Any]], Dict[str, Any]]] = {}


def register_reproducer(kind: str) -> Callable[[Callable], Callable]:
    """Register the function that recomputes results of a given ``kind``."""

    def decorator(func: Callable[[Any, Dict[str, Any]], Dict[str, Any]]) -> Callable:
        _REPRODUCERS[str(kind)] = func
        return func

    return decorator


def available_reproducers() -> Tuple[str, ...]:
    return tuple(sorted(_REPRODUCERS))


def compare_payloads(
    stored: Mapping[str, Any],
    fresh: Mapping[str, Any],
    rtol: float = 1e-6,
    atol: float = 1e-9,
) -> Tuple[bool, Dict[str, str]]:
    """
    Compare a stored payload with a freshly computed one, field by field.

    Numeric fields are compared with a tolerance; everything else by equality. Returns
    ``(matched, differences)`` where ``differences`` maps a field name to a short
    description, so the UI can show exactly what moved rather than only that something
    did.
    """
    differences: Dict[str, str] = {}
    for key in sorted(set(stored) | set(fresh)):
        if key.startswith("_"):
            continue
        if key not in stored:
            differences[key] = "missing from the stored result"
            continue
        if key not in fresh:
            differences[key] = "not produced by the recomputation"
            continue

        a, b = stored[key], fresh[key]
        if isinstance(a, (int, float)) and isinstance(b, (int, float)):
            if not (np.isnan(float(a)) and np.isnan(float(b))) and \
                    not np.isclose(float(a), float(b), rtol=rtol, atol=atol):
                differences[key] = f"{a!r} -> {b!r}"
        elif isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
            # A payload list may be numbers (compare with a tolerance) or text such as a
            # list of warnings (compare exactly). Coercing text to float raises, so the
            # numeric path is attempted and falls back rather than assuming.
            try:
                arr_a = np.asarray(a, dtype=float)
                arr_b = np.asarray(b, dtype=float)
            except (TypeError, ValueError):
                if list(a) != list(b):
                    differences[key] = f"{len(a)} item(s) -> {len(b)}, contents differ"
                continue
            if arr_a.shape != arr_b.shape:
                differences[key] = f"shape {arr_a.shape} -> {arr_b.shape}"
            elif not np.allclose(arr_a, arr_b, rtol=rtol, atol=atol, equal_nan=True):
                worst = float(np.nanmax(np.abs(arr_a - arr_b)))
                differences[key] = f"largest element difference {worst:.3g}"
        elif a != b:
            differences[key] = f"{a!r} -> {b!r}"

    return (not differences), differences


def reproduce(project: Any, result_id: int, rtol: float = 1e-6) -> Dict[str, Any]:
    """
    Recompute a stored result from its recorded parameters and compare.

    Args:
        project: an :class:`modules.receiver_function.core.rf_db.RFProject`.
        result_id: the row to reproduce.
        rtol: relative tolerance for the numeric comparison.

    Returns:
        A report dict with ``matched`` (bool), ``differences``, the stored and fresh
        payloads, and the provenance row. ``status`` is one of ``reproduced``,
        ``mismatch``, ``no_reproducer`` or ``missing``.

    Notes:
        A mismatch is not automatically a bug: if the stored provenance version differs
        from :data:`MODULE_VERSION` the computation itself has changed, and the report
        says so in ``version_changed``.
    """
    stored_result = project.get_result(result_id)
    if stored_result is None:
        return {"status": "missing", "matched": False, "result_id": result_id,
                "message": f"no result with id {result_id}"}

    kind = str(stored_result.get("kind", ""))
    reproducer = _REPRODUCERS.get(kind)
    provenance = (project.get_provenance(stored_result["provenance_id"])
                  if stored_result.get("provenance_id") else None)
    version_changed = bool(provenance and provenance.get("version") != MODULE_VERSION)

    if reproducer is None:
        return {
            "status": "no_reproducer", "matched": False, "kind": kind,
            "result_id": result_id, "provenance": provenance,
            "version_changed": version_changed,
            "message": (f"no reproducer registered for result kind {kind!r}; "
                        f"known kinds: {', '.join(available_reproducers()) or 'none'}"),
        }

    fresh = reproducer(project, stored_result)
    matched, differences = compare_payloads(stored_result.get("payload", {}), fresh, rtol=rtol)

    return {
        "status": "reproduced" if matched else "mismatch",
        "matched": matched,
        "kind": kind,
        "result_id": result_id,
        "differences": differences,
        "stored_payload": stored_result.get("payload", {}),
        "fresh_payload": fresh,
        "params": stored_result.get("params", {}),
        "provenance": provenance,
        "version_changed": version_changed,
        "message": (
            "Recomputation matches the stored result."
            if matched else
            ("Recomputation differs. The module version changed since this result was "
             "stored, so the computation itself may have been revised."
             if version_changed else
             "Recomputation differs from the stored result at the same module version; "
             "the inputs on disk have probably changed.")
        ),
    }
