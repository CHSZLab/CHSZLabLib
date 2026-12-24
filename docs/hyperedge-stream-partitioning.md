# Hyperedge-Stream Hypergraph Partitioning (HedgeStream)

**Original Repository:** [https://github.com/KaHIP/HedgeStream](https://github.com/KaHIP/HedgeStream)

---

## Overview

HedgeStream partitions the nodes of a hypergraph into k balanced blocks while the **hyperedges (nets)** arrive one by one. [FREIGHT](streaming-hypergraph-partitioning.md) streams the nodes with their incident nets instead. An hMETIS file lists the nets, so HedgeStream can read it directly, without converting it and without holding it in memory. It keeps a small sketch per node and a bounded buffer of nets.

| Objective | Identifier | Minimizes |
|-----------|------------|-----------|
| Connectivity | `"connectivity"` | Sum over all nets of (number of blocks touched - 1); default |
| Cut-net | `"cut_net"` | Number of nets that touch more than one block |

There are four ways to pass the hypergraph:

| Input | Interface | Memory for the input |
|-------|-----------|----------------------|
| `HyperGraph` object | `Decomposition.hyperedge_stream_partition(hg, ...)` | the whole hypergraph |
| hMETIS file | `Decomposition.hyperedge_stream_partition("file.hgr", ...)` | the whole hypergraph |
| hMETIS file, streamed | `Decomposition.hyperedge_stream_partition("file.hgr", stream_from_disk=True, ...)` | one chunk of the file |
| Net by net, or in batches | `HedgeStreamPartitioner` | none |

### Identical partitions

CHSZLabLib links the original C++ library; nothing is reimplemented. HedgeStream is deterministic and has no random seed. All interfaces compute **bit-identical partitions** for the same nets in the same order, with the same order of nodes inside each net. `read_hmetis` keeps the order of the file; `HyperGraph.from_edge_list` sorts the nodes of each net.

The `hedgestream` command line program computes the same partitions if it is compiled without fused multiply-adds, which round differently:

```console
cmake -S . -B build -DCMAKE_CXX_FLAGS=-ffp-contract=off && cmake --build build --parallel
```

Linux and macOS can compute different partitions of the same hypergraph, because HedgeStream v1.0 leaves the order of some ties to the C++ standard library. On each platform, all interfaces agree.

---

## `Decomposition.hyperedge_stream_partition()`

### Signature

```python
Decomposition.hyperedge_stream_partition(
    hg: HyperGraph | str | os.PathLike,
    k: int = 2,
    imbalance: float = 3.0,
    objective: str = "connectivity",
    num_streams_passes: int = 5,
    buffer_capacity: int = 16384,
    stream_from_disk: bool = False,
) -> StreamHypergraphPartitionResult
```

### Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `hg` | `HyperGraph` or path | *required* | Input hypergraph, or path to an hMETIS file. |
| `k` | `int` | `2` | Number of partition blocks (must be >= 2). |
| `imbalance` | `float` | `3.0` | Allowed imbalance in percent (3.0 = 3%). |
| `objective` | `str` | `"connectivity"` | `"connectivity"` or `"cut_net"`. |
| `num_streams_passes` | `int` | `5` | Number of passes over the nets. One pass is fastest, more passes improve quality. |
| `buffer_capacity` | `int` | `16384` | Defer nets with few assigned nodes in a buffer of at most this many nets. `0` disables the buffer: every net is processed on arrival. |
| `stream_from_disk` | `bool` | `False` | If `hg` is a path, read the file in small chunks in every pass instead of loading it once, like the option `--stream` of the program. Needs less memory but more time. |

Node and hyperedge weights are ignored, with a warning. Nets with fewer than two nodes have no influence.

### Returns

**`StreamHypergraphPartitionResult`**

| Field | Type | Description |
|-------|------|-------------|
| `assignment` | `np.ndarray` (int32) | Partition block ID for each node. |

### Example

```python
from chszlablib import HyperGraph, Decomposition

hg = HyperGraph.from_edge_list([[0, 1, 2], [2, 3, 4], [4, 5, 0]], num_nodes=6)
result = Decomposition.hyperedge_stream_partition(hg, k=2)
print(f"Assignment: {result.assignment}")

# Stream a file that does not fit into memory from disk, in a single pass
result = Decomposition.hyperedge_stream_partition("huge.hgr", k=64, num_streams_passes=1,
                                                  stream_from_disk=True)
```

---

## `HedgeStreamPartitioner` (True Streaming Class)

For nets that arrive one at a time. No net is stored except in the buffer; with `buffer_capacity=0`, no net is stored at all.

### Constructor

```python
HedgeStreamPartitioner(
    num_nodes: int,
    num_nets: int,
    k: int = 2,
    imbalance: float = 3.0,
    objective: str = "connectivity",
    buffer_capacity: int = 16384,
)
```

`num_nets` is the number of nets with at least two nodes in one pass. It scales the balance penalty. If it is not known in advance, an estimate works, but only the exact number gives the same partition as the other interfaces.

### Methods

| Method | Description |
|--------|-------------|
| `add_net(nodes)` | Process the next net, a sequence of distinct node IDs. |
| `add_nets(eptr, everts)` | Process many nets in one call; net `i` is `everts[eptr[i]:eptr[i + 1]]`. Same result as `add_net` for each of them, but faster. |
| `end_pass()` | End the current pass. The next net starts another pass over the same nets. |
| `get_assignment()` | End the current pass and return a `StreamHypergraphPartitionResult`. |

### Example

```python
from chszlablib import HedgeStreamPartitioner

nets = [[0, 1, 2], [2, 3, 4], [4, 5, 0]]
hp = HedgeStreamPartitioner(num_nodes=6, num_nets=3, k=2)
for net in nets:
    hp.add_net(net)
result = hp.get_assignment()
print(f"Assignment: {result.assignment}")

# The same nets in batches of two
eptr, everts = [0, 3, 6, 9], [0, 1, 2, 2, 3, 4, 4, 5, 0]
hp = HedgeStreamPartitioner(num_nodes=6, num_nets=3, k=2)
for first in range(0, 3, 2):
    hp.add_nets(eptr[first:first + 3], everts)
print(f"Assignment: {hp.get_assignment().assignment}")
```

---

## Performance Disclaimer

> `HedgeStreamPartitioner.add_net` crosses the Python/C++ boundary for every net; `add_nets` does so once per batch. If the nets are in a file, pass its path to `hyperedge_stream_partition` instead. **For maximum performance, use the original C++ implementation directly from the [HedgeStream repository](https://github.com/KaHIP/HedgeStream).**

---

## References

```bibtex
@article{hedgestream2026,
  author     = {Christian Schulz},
  title      = {Balanced Hypergraph Partitioning in the Hyperedge-Stream Model},
  journal    = {CoRR},
  volume     = {abs/2612.22993},
  year       = {2026},
  url        = {https://arxiv.org/abs/2612.22993},
  doi        = {10.48550/arXiv.2612.22993},
  eprinttype = {arXiv},
  eprint     = {2612.22993}
}
```
