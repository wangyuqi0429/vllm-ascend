from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from numbers import Integral
from typing import Any, NamedTuple

import torch
from vllm.config import ParallelConfig
from vllm.platforms import current_platform
from vllm.platforms.interface import set_assigned_physical_gpu_ids

from vllm_ascend.distributed.kv_transfer.kv_pool.ascend_store.buffer import BufferDescriptor, MemoryLocation

# QoS range supported by the pooled KV store backends. A larger value
# means a higher transfer priority.
QOS_VALUE_MIN = 0
QOS_VALUE_MAX = 7
QOS_WARNING_THRESHOLD = 4


def parse_qos_from_extra_config(extra_config: dict[str, Any] | None) -> int | None:
    """Parse and validate the ``qos_priority`` field of kv_connector_extra_config.

    Returns None when the field is absent; otherwise the QoS integer in
    [QOS_VALUE_MIN, QOS_VALUE_MAX]. Only integers are supported; an invalid
    value fails fast with a clear error instead of an obscure failure inside
    the store backends.
    """
    if not extra_config or "qos_priority" not in extra_config:
        return None
    qos = extra_config["qos_priority"]
    if isinstance(qos, bool) or not isinstance(qos, int) or not (QOS_VALUE_MIN <= qos <= QOS_VALUE_MAX):
        raise ValueError(
            f"Invalid qos_priority {qos!r} in kv_connector_extra_config: "
            f"QoS must be an integer in [{QOS_VALUE_MIN}, {QOS_VALUE_MAX}]."
        )
    return qos


class BatchResultShapeError(RuntimeError):
    """Raised when a backend returns malformed per-key batch results."""


def require_aligned_batch_results(
    operation: str,
    keys: list[str],
    results: Iterable[int] | None,
) -> list[int]:
    """Return integer results after validating one result per input key."""
    try:
        raw_values = list(results) if results is not None else []
    except (TypeError, ValueError) as exc:
        raise BatchResultShapeError(f"{operation} returned non-integer batch results") from exc
    if any(isinstance(value, bool) or not isinstance(value, Integral) for value in raw_values):
        raise BatchResultShapeError(f"{operation} returned non-integer batch results")
    values = [int(value) for value in raw_values]
    if len(values) != len(keys):
        raise BatchResultShapeError(f"{operation} returned {len(values)} results for {len(keys)} keys")
    return values


def uses_strict_get_results(store: Any) -> bool:
    """Whether a partially failed batch get must fail the whole request.

    Single source of truth for the ``Backend.strict_get_results`` capability so
    callers never branch on the backend name. The flag is a literal ``bool``
    defined on ``Backend`` (``True`` only for backends requiring it).
    """
    return getattr(store, "strict_get_results", False) is True


def uses_exists_check_before_put(store: Any) -> bool:
    """Whether put must be preceded by a connector-side existence check.

    Single source of truth for the ``Backend.requires_exists_before_put``
    capability so callers stop re-deriving it with a per-call ``getattr``
    default.
    """
    return bool(getattr(store, "requires_exists_before_put", True))


def put_success_flags(results: bool | list[bool] | None, keys: list[str]) -> list[bool]:
    """Normalize a backend ``put()`` tri-state result to one flag per key.

    ``list[bool]`` is returned as one flag per key (the caller validates the
    length); a bare ``bool`` is broadcast to every key; ``None`` marks a
    legacy backend that reports failures by raising, so it counts as success.
    """
    if isinstance(results, list):
        return [bool(value) for value in results]
    return [results is not False] * len(keys)


def get_batch_failed(results: list[int] | None, keys: list[str]) -> bool:
    """Whether a backend ``get()`` result must fail the whole batch.

    True when the backend reported no status, returned the wrong number of
    per-key statuses, or reported any non-zero (failed) status.
    """
    return results is None or len(results) != len(keys) or any(value != 0 for value in results)


def get_status_codes(results: list[int] | None, keys: list[str]) -> list[int]:
    """Normalize a backend ``get()`` result to one status per key.

    Backends report zero on success and a non-zero status on failure; ``None``
    (the batch could not be attempted) expands to a failed status for every
    key so callers can handle failures uniformly.
    """
    if results is None:
        return [1] * len(keys)
    return [int(value) for value in results]


class GetOutcome(NamedTuple):
    """A ``get()`` batch's failure flag and normalized per-key status codes."""

    failed: bool
    status_codes: list[int]


def summarize_get_results(results: list[int] | None, keys: list[str]) -> GetOutcome:
    """Derive the batch-failure flag and per-key status codes from one get() result."""
    return GetOutcome(get_batch_failed(results, keys), get_status_codes(results, keys))


def get_scheduler_device_id(parallel_config: ParallelConfig) -> int:
    """Resolve a scheduler's device without creating an NPU context."""
    assigned_ids = parallel_config.assigned_physical_gpu_ids
    if assigned_ids is not None:
        set_assigned_physical_gpu_ids(assigned_ids)
        return current_platform.logical_device_id_to_visible_device_id(0)
    return torch.npu.current_device()


def set_scheduler_device(parallel_config: ParallelConfig) -> None:
    torch.npu.set_device(get_scheduler_device_id(parallel_config))


# Values of ``Backend.layerwise_data_plane``: the layerwise data plane a
# backend implements. Callers compare against these constants instead of
# repeating raw string literals.
LAYERWISE_PLANE_BLOCK_KEY = "block_key"
LAYERWISE_PLANE_GVA = "gva"


class Backend(ABC):
    store: Any | None = None
    layerwise_data_plane: str | None = None
    # Whether the connector must filter existing keys before calling put().
    requires_exists_before_put: bool = True
    strict_get_results: bool = False

    @classmethod
    def validate_hisparse_colocated_config(cls) -> None:
        """Opt in to whole-block transfer of both DDR and device buffers."""
        raise ValueError(f"{cls.__name__} does not support mixed Host/Device bulk transfers")

    @abstractmethod
    def __init__(self, parallel_config: ParallelConfig, lazy_init: bool = False):
        pass

    @classmethod
    def create_scheduler_client(cls, parallel_config: ParallelConfig):
        return cls(parallel_config)

    def close(self) -> None:
        """Release backend resources after all store operations have stopped."""
        return None

    def ensure_initialized(self) -> None:
        """Initialize the store if this backend supports lazy initialization."""
        return None

    # The connector and scheduler need these capabilities before a store client exists.
    @classmethod
    def bind_layerwise_keys(
        cls,
        *,
        vllm_config: Any,
        kv_cache_config: Any,
        model_name: str,
        use_hybrid: bool,
        grouped_block_size: list[int],
    ) -> Any:
        raise NotImplementedError(f"{cls.__name__} does not support layerwise keys")

    @classmethod
    def fence_drains_recv(cls) -> bool:
        return False

    @classmethod
    def send_fence_backlog(cls) -> int:
        return 0

    @abstractmethod
    def set_device(self):
        pass

    @abstractmethod
    def register_buffer(self, buffers: list[BufferDescriptor]) -> None:
        """Register typed ranges; Host buffers require checked registration."""
        pass

    @abstractmethod
    def exists(self, keys: list[str]) -> list[int]:
        pass

    def batch_is_exist(self, keys: list[str]) -> list[int]:
        return self.exists(keys)

    def batch_is_readable(self, keys: list[str]) -> list[bool]:
        """Return whether each key is committed and readable.

        Layerwise backends may use different metadata and data planes to
        determine readiness, so each supporting backend owns this mapping.
        """
        raise NotImplementedError(f"{type(self).__name__} does not support batch_is_readable")

    def batch_get_key_info(self, keys: list[str], *, for_load: bool = False):
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_key_info")

    def batch_alloc(self, keys: list[str], sizes: list[int], lease_ttl_ms: int = 0) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_alloc")

    def batch_add_lease(self, keys: list[str], lease_ttl_ms: int = 0) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_add_lease")

    def batch_remove_lease(self, keys: list[str]) -> int:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_remove_lease")

    def batch_write_finish(self, keys: list[str], results: list[int]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_write_finish")

    def validate_layerwise_support(self) -> None:
        raise NotImplementedError(f"{type(self).__name__} does not support block-key layerwise transfer")

    def batch_put_start(self, keys: list[str], sizes: list[int]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_put_start")

    def batch_copy_put(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_dst_offsets: list[list[int]],
    ) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_put")

    def batch_commit(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_commit")

    def batch_revoke(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_revoke")

    def batch_get_start(self, keys: list[str]) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_start")

    def batch_copy_get(
        self,
        keys: list[str],
        all_buffers: list[list[int]],
        all_sizes: list[list[int]],
        all_src_offsets: list[list[int]],
    ) -> list[int]:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_copy_get")

    def batch_get_end(self, keys: list[str]) -> int:
        raise NotImplementedError(f"{type(self).__name__} does not support batch_get_end")

    @abstractmethod
    def put(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ) -> bool | list[bool] | None:
        """Store a batch, returning False for a detected backend failure.

        A per-key boolean list preserves partial-success information. ``None``
        remains valid for legacy backends that report failures by raising.
        ``memory_location`` identifies the local source buffers for this batch.
        ``None`` uses the original backend path and its result conventions.
        """
        pass

    @abstractmethod
    def get(
        self,
        keys: list[str],
        addrs: list[list[int]],
        sizes: list[list[int]],
        *,
        memory_location: MemoryLocation | None = None,
    ):
        """Read a batch into local buffers at the given memory location.

        Returns one status per key (zero on success). ``None`` for
        ``memory_location`` uses the original backend path.
        """
        pass
