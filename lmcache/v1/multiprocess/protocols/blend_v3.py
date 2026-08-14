# SPDX-License-Identifier: Apache-2.0
"""Blend V3 protocol definitions."""

# First Party
from lmcache.v1.multiprocess.custom_types import (
    CBMatchResult,
    CBUnifiedLookupResult,
    DeviceIPCWrapper,
    IPCCacheServerKey,
)
from lmcache.v1.multiprocess.protocols.base import HandlerType, ProtocolDefinition

REQUEST_NAMES = [
    "CB_REGISTER_ROPE_V3",
    "CB_UNREGISTER_ROPE_V3",
    "CB_RETRIEVE_PRE_COMPUTED_V3",
    "CB_UNIFIED_LOOKUP",
    "AUX_PUT",
    "AUX_GET_BY_HASH_IPC",
    "CB_SNAPSHOT_PUT",
    "CB_SNAPSHOT_GET",
]


def get_protocol_definitions() -> dict[str, ProtocolDefinition]:
    """Return V3 blend protocol definitions."""
    return {
        # Register rope state on a previously-registered instance.
        # Payload: (instance_id, cos_sin_caches_ipc, head_size, is_neox_style,
        #           group_to_cache, group_rot).
        # cos_sin_caches_ipc: one IPC handle per distinct rope (dual-RoPE
        # models send two); group_to_cache maps engine group
        # idx -> cache idx (empty = all groups use cache 0).
        # group_rot: per-engine-group rope window [offset_elems, width_elems]
        # ([] entry = skip that group's re-RoPE; empty list = legacy
        # inference). MLA models must declare it — see cb_register_rope.
        # Returns: None.
        "CB_REGISTER_ROPE_V3": ProtocolDefinition(
            payload_classes=[
                int,
                list[DeviceIPCWrapper],
                int,
                bool,
                list[int],
                list[list[int]],
            ],
            response_class=None,
            handler_type=HandlerType.SYNC,
        ),
        # Drop rope state (paged KV cache lives on; use UNREGISTER_KV_CACHE).
        # Payload: (instance_id,). Returns: None.
        "CB_UNREGISTER_ROPE_V3": ProtocolDefinition(
            payload_classes=[int],
            response_class=None,
            handler_type=HandlerType.SYNC,
        ),
        # Retrieve pre-computed chunks into the request's paged blocks.
        # Payload: (key, cb_match_result, gpu_block_ids, instance_id,
        #           event_ipc_handle).
        # gpu_block_ids is per engine group (list[list[int]]).
        "CB_RETRIEVE_PRE_COMPUTED_V3": ProtocolDefinition(
            payload_classes=[
                IPCCacheServerKey,
                list[CBMatchResult],
                list[list[int]],
                int,
                bytes,
            ],
            response_class=tuple[bytes, bool],
            handler_type=HandlerType.BLOCKING,
        ),
        # Unified lookup: server runs prefix lookup + non-prefix fingerprint
        # match in one RPC, reconciles, and prefetches only the complement.
        # Payload:
        #   - key: IPCCacheServerKey carrying the query token IDs.
        #   - tp_size: tensor-parallel size (for MLA multi-reader locking,
        #     mirrors LOOKUP).
        # Returns: CBUnifiedLookupResult(prefix_coverage_tokens,
        #          non_prefix_segments).
        "CB_UNIFIED_LOOKUP": ProtocolDefinition(
            payload_classes=[IPCCacheServerKey, int],
            # Nullable: handler returns None to defer until both the prefix and
            # the sparse chunks are in L1 (mirrors dense QUERY_PREFETCH_STATUS).
            response_class=CBUnifiedLookupResult | None,
            handler_type=HandlerType.BLOCKING,
        ),
        # Opaque per-chunk blob store, content-hash keyed (see AuxBlobStore).
        # Payload: (key, group, sizes, blob_ipc). Returns: success.
        "AUX_PUT": ProtocolDefinition(
            payload_classes=[
                IPCCacheServerKey,
                int,
                list[int],
                DeviceIPCWrapper,
            ],
            response_class=bool,
            handler_type=HandlerType.BLOCKING,
        ),
        # GPU-IPC retrieve into a worker-exported buffer, event-gated.
        # Payload: (key, group, chunk_hashes, sizes, dst_ipc, instance_id,
        #           event_ipc_handle). Returns: (event_ipc_handle, ok).
        "AUX_GET_BY_HASH_IPC": ProtocolDefinition(
            payload_classes=[
                IPCCacheServerKey,
                int,
                list[bytes],
                list[int],
                DeviceIPCWrapper,
                int,
                bytes,
            ],
            response_class=tuple[bytes, bool],
            handler_type=HandlerType.BLOCKING,
        ),
        # Prompt-end snapshot store (opaque blob; keyed by chain hash + tail
        # tokens + worker id — state is TP-sharded).
        # Payload: (key [full prompt tokens], sizes, blob_ipc, instance_id,
        #           event_ipc_handle). Returns: success.
        "CB_SNAPSHOT_PUT": ProtocolDefinition(
            payload_classes=[
                IPCCacheServerKey,
                list[int],
                DeviceIPCWrapper,
                int,
                bytes,
            ],
            response_class=bool,
            handler_type=HandlerType.BLOCKING,
        ),
        # Fetch the snapshot promised by a CB_UNIFIED_LOOKUP hit (CUDA IPC,
        # event-gated). Payload: (key, dst_ipc, instance_id,
        # event_ipc_handle). Returns: (event_ipc_handle, ok).
        "CB_SNAPSHOT_GET": ProtocolDefinition(
            payload_classes=[
                IPCCacheServerKey,
                DeviceIPCWrapper,
                int,
                bytes,
            ],
            response_class=tuple[bytes, bool],
            handler_type=HandlerType.BLOCKING,
        ),
    }
