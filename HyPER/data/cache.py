"""Contiguous, memory-mapped PyG graph cache; no per-event pickle storage."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch
from torch_geometric.data import Batch

from .dataset import HyPERData, HyPERDataset

NODE = ("x", "node_p4", "node_ids", "node_truth_ids")
EDGE = ("edge_attr", "edge_attr_t", "edge_attr_t_class")
HYPER = ("hyperedge_attr_t", "hyperedge_attr_t_class")
EVENT = ("u", "cls_t", "source_event_index", "edge_reco_active", "hyperedge_reco_active")
INDICES = ("edge_index", "hyperedge_index")
ALL = NODE + EDGE + HYPER + EVENT + INDICES
GROUP = {**dict.fromkeys(NODE, "node"),
         **dict.fromkeys(EDGE + ("edge_index",), "edge"),
         **dict.fromkeys(HYPER + ("hyperedge_index",), "hyper"),
         **dict.fromkeys(EVENT, "event")}


def _numpy(value, name):
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"Expected tensor for {name}, got {type(value)}")
    return value.detach().cpu().numpy()


class GraphCache:
    def __init__(self, root, name, config=None, chunk_size=None, force_reload=False):
        self.root = Path(root)
        self.name = str(name)
        self.path = self.root / f"{name}.cache"
        self.chunk_size = max(1, int(chunk_size or os.getenv("HYPER_PREPROCESS_CHUNK_SIZE", "1024")))
        self.config = HyPERDataset._resolve_graph_config(root=str(root), config=config)
        self.config_hash = hashlib.sha256(json.dumps(
            self.config, sort_keys=True, separators=(",", ":"), default=str,
        ).encode()).hexdigest()
        self.master = HyPERDataset(root=str(root), name=name, config=self.config)
        self.size = len(self.master)
        self._arrays = self._ptr = self._pid = None
        if self.size <= 0:
            raise ValueError("Cannot cache an empty graph dataset")
        if force_reload and self.path.exists():
            shutil.rmtree(self.path)
        if not (self.path / "metadata.json").is_file():
            if self.path.exists():
                raise RuntimeError(f"Incomplete cache at {self.path}; remove it before rebuilding")
            self._build()
        with open(self.path / "metadata.json", encoding="utf-8") as f:
            metadata = json.load(f)
        if (metadata.get("version") != 1 or metadata.get("size") != self.size
                or metadata.get("config_hash") != self.config_hash):
            raise RuntimeError(f"Cache metadata mismatch: {self.path}. Rebuild explicitly.")
        self.index_rows = metadata["index_rows"]

    def __len__(self):
        return self.size

    def _chunks(self):
        for start in range(0, self.size, self.chunk_size):
            yield start, min(start + self.chunk_size, self.size)

    def _build(self):
        lock = Path(str(self.path) + ".lock")
        try:
            fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError as exc:
            raise RuntimeError(f"Another cache build may be running: {lock}") from exc
        os.close(fd)
        tmp = Path(str(self.path) + f".tmp.{os.getpid()}")
        try:
            tmp.mkdir(parents=True, exist_ok=False)
            self._write(tmp)
            os.rename(tmp, self.path)
        finally:
            if tmp.exists():
                shutil.rmtree(tmp)
            lock.unlink(missing_ok=True)

    def _write(self, output):
        counts = {key: np.zeros(self.size, dtype=np.int64) for key in ("node", "edge", "hyper")}
        shapes, dtypes = {}, {}
        index_rows = {"edge_index": 2, "hyperedge_index": 2}
        print(f"[HyPER] Scanning {self.size} graphs for {self.path}", flush=True)
        for start, end in self._chunks():
            graphs = self.master.processing_chunk(start, end)
            if len(graphs) != end - start:
                raise RuntimeError("Graph builder returned wrong chunk length")
            for offset, graph in enumerate(graphs):
                i = start + offset
                counts["node"][i] = graph.x.size(0)
                counts["edge"][i] = graph.edge_index.size(1)
                counts["hyper"][i] = graph.hyperedge_index.size(1)
                if graph.hyperedge_index.size(1):
                    index_rows["hyperedge_index"] = graph.hyperedge_index.size(0)
                for key in ALL:
                    value = _numpy(getattr(graph, key), key)
                    if key not in shapes:
                        shapes[key], dtypes[key] = tuple(value.shape), value.dtype.str
                    elif key not in INDICES and value.shape[1:] != shapes[key][1:]:
                        raise ValueError(f"Inconsistent trailing dimensions for {key}: {value.shape}")
                    if value.dtype.str != dtypes[key]:
                        raise TypeError(f"Inconsistent dtype for {key}")
        ptr = {}
        for key, cnt in counts.items():
            ptr[key] = np.concatenate(([0], np.cumsum(cnt, dtype=np.int64)))
            np.save(output / f"{key}_ptr.npy", ptr[key])
        arrays = {}
        for key in ALL:
            group = GROUP[key]
            if key in INDICES:
                shape = (index_rows[key], int(ptr[group][-1]))
            elif group == "event":
                shape = (self.size,) + shapes[key][1:]
            else:
                shape = (int(ptr[group][-1]),) + shapes[key][1:]
            arrays[key] = np.lib.format.open_memmap(
                output / f"{key}.npy", mode="w+", dtype=np.dtype(dtypes[key]), shape=shape,
            )
        print("[HyPER] Writing contiguous graph arrays", flush=True)
        for start, end in self._chunks():
            for offset, graph in enumerate(self.master.processing_chunk(start, end)):
                i = start + offset
                for key in ALL:
                    value = _numpy(getattr(graph, key), key)
                    group = GROUP[key]
                    if group == "event":
                        if value.shape[0] != 1:
                            raise ValueError(f"Expected singleton event dimension for {key}: {value.shape}")
                        arrays[key][i] = value[0]
                    elif key in INDICES:
                        lo, hi = ptr[group][i:i + 2]
                        if value.shape[1] and value.shape[0] != index_rows[key]:
                            raise ValueError(f"Inconsistent index rank for {key}")
                        if hi > lo:
                            arrays[key][:, lo:hi] = value
                    else:
                        lo, hi = ptr[group][i:i + 2]
                        arrays[key][lo:hi] = value
        for array in arrays.values():
            array.flush()
        with open(output / "metadata.json", "w", encoding="utf-8") as f:
            json.dump({"version": 1, "size": self.size, "config_hash": self.config_hash,
                       "index_rows": index_rows}, f, indent=2)
        print(f"[HyPER] Cache ready: {self.path}", flush=True)

    def _open(self):
        pid = os.getpid()
        if self._arrays is not None and self._pid == pid:
            return
        self._arrays = {}
        for key in ALL:
            path = self.path / f"{key}.npy"
            try:
                self._arrays[key] = np.load(path, mmap_mode="r", allow_pickle=False)
            except ValueError:
                self._arrays[key] = np.load(path, allow_pickle=False)  # zero-length array
        self._ptr = {key: np.load(self.path / f"{key}_ptr.npy", mmap_mode="r", allow_pickle=False)
                     for key in ("node", "edge", "hyper")}
        self._pid = pid

    @staticmethod
    def _positions(ptr, events):
        starts = ptr[events]
        lengths = ptr[events + 1] - starts
        ends = np.cumsum(lengths, dtype=np.int64)
        positions = np.arange(int(ends[-1]), dtype=np.int64)
        positions += np.repeat(starts - (ends - lengths), lengths)
        return positions, lengths

    def batch(self, indices):
        self._open()
        events = np.asarray(indices, dtype=np.int64)
        if events.ndim != 1 or not events.size:
            raise ValueError("Expected nonempty one-dimensional event indices")
        if np.any(events < 0) or np.any(events >= self.size):
            raise IndexError("Event index outside cache")
        node_idx, node_len = self._positions(self._ptr["node"], events)
        edge_idx, edge_len = self._positions(self._ptr["edge"], events)
        hyper_idx, hyper_len = self._positions(self._ptr["hyper"], events)
        b = Batch()
        for keys, positions in ((NODE, node_idx), (EDGE, edge_idx), (HYPER, hyper_idx), (EVENT, events)):
            for key in keys:
                b[key] = torch.from_numpy(np.array(self._arrays[key][positions], copy=True))
        offsets = np.cumsum(node_len, dtype=np.int64) - node_len
        for key, positions, lengths in (("edge_index", edge_idx, edge_len),
                                        ("hyperedge_index", hyper_idx, hyper_len)):
            raw = np.array(self._arrays[key][:, positions], copy=True)
            raw += np.repeat(offsets, lengths)[None, :]
            b[key] = torch.from_numpy(raw)
        b.batch = torch.repeat_interleave(torch.arange(len(events)), torch.from_numpy(node_len.copy()))
        b.ptr = torch.from_numpy(np.concatenate(([0], np.cumsum(node_len, dtype=np.int64))).copy())
        b._num_graphs = len(events)
        return b

    def get(self, index):
        b = self.batch([int(index)])
        data = HyPERData()
        for key in ALL:
            data[key] = b[key]
        return data

    def __getstate__(self):
        state = self.__dict__.copy()
        state["_arrays"] = state["_ptr"] = state["_pid"] = None
        return state
