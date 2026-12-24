"""Tests for HedgeStream hypergraph partitioning in the hyperedge-stream model."""

import os
import random
import subprocess
import sys
import zlib

import numpy as np
import pytest

from chszlablib import (
    Decomposition,
    HedgeStreamPartitioner,
    HyperGraph,
    StreamHypergraphPartitionResult,
    read_hmetis,
)

SMALL_NETS = [[0, 1, 2], [2, 3, 4], [4, 5, 0]]
PLATFORM_SEED, PLATFORM_CHECKSUM = 41, 110214335


def make_nets(num_nodes=600, num_nets=1500, seed=1):
    """Local nets with pins in random order, some with one pin, some large."""
    rng = random.Random(seed)
    nets = []
    for _ in range(num_nets):
        size = rng.choice([1, 2, 2, 3, 4, 7, 12] + [150] * (rng.random() < 0.1))
        center = rng.randrange(num_nodes)
        spread = max(25, size)
        net = list({(center + rng.randrange(-spread, spread)) % num_nodes for _ in range(size)})
        rng.shuffle(net)
        nets.append(net)
    return nets


def write_file(path, nets, num_nodes):
    lines = [f"{len(nets)} {num_nodes}"] + [" ".join(str(v + 1) for v in net) for net in nets]
    path.write_text("\n".join(lines) + "\n")
    return path


def stream(nets, num_nodes, num_streams_passes=5, **parameters):
    num_nets = sum(len(net) >= 2 for net in nets)
    partitioner = HedgeStreamPartitioner(num_nodes, num_nets, **parameters)
    for _ in range(num_streams_passes):
        for net in nets:
            partitioner.add_net(net)
        partitioner.end_pass()
    return partitioner.get_assignment().assignment


def stream_batches(nets, num_nodes, batch_size, dtype=np.int32, num_streams_passes=5, **parameters):
    eptr = np.cumsum([0] + [len(net) for net in nets])
    everts = np.array([v for net in nets for v in net], dtype=dtype)
    num_nets = sum(len(net) >= 2 for net in nets)
    partitioner = HedgeStreamPartitioner(num_nodes, num_nets, **parameters)
    for _ in range(num_streams_passes):
        for first in range(0, len(nets), batch_size):
            partitioner.add_nets(eptr[first:first + batch_size + 1], everts)
        partitioner.end_pass()
    return partitioner.get_assignment().assignment


def connectivity(nets, assignment):
    return sum(len(set(assignment[net])) - 1 for net in nets)


CONFIGURATIONS = [
    {},
    {"k": 8, "objective": "cut_net"},
    {"k": 8, "num_streams_passes": 1},
    {"k": 8, "num_streams_passes": 1, "buffer_capacity": 0},
    {"k": 16, "num_streams_passes": 3, "buffer_capacity": 50, "imbalance": 0.1},
    {"k": 300, "imbalance": 10},  # 16-bit block ids
    {"k": 5, "objective": "cut_net", "buffer_capacity": 0, "imbalance": 0},
]


class TestAllInterfacesAgree:
    """Bit-identical partitions, no matter how the hypergraph is passed."""

    @pytest.mark.parametrize("parameters", CONFIGURATIONS, ids=str)
    @pytest.mark.parametrize("num_nodes", [600, 650])  # 650: nodes without nets
    def test_agree(self, tmp_path, parameters, num_nodes):
        nets = make_nets()
        path = write_file(tmp_path / "g.hgr", nets, num_nodes)

        from_file = Decomposition.hyperedge_stream_partition(path, **parameters).assignment
        from_disk = Decomposition.hyperedge_stream_partition(
            path, stream_from_disk=True, **parameters).assignment
        np.testing.assert_array_equal(from_disk, from_file)
        in_memory = Decomposition.hyperedge_stream_partition(
            read_hmetis(path), **parameters).assignment
        np.testing.assert_array_equal(in_memory, from_file)
        np.testing.assert_array_equal(stream(nets, num_nodes, **parameters), from_file)
        np.testing.assert_array_equal(stream_batches(nets, num_nodes, 64, **parameters), from_file)

        k = parameters.get("k", 2)
        limit = (1 + parameters.get("imbalance", 3.0) / 100) * -(-num_nodes // k)
        assert from_file.shape == (num_nodes,)
        assert from_file.min() >= 0 and from_file.max() < k
        assert np.bincount(from_file).max() <= limit + 1e-9

    @pytest.mark.skipif("HEDGESTREAM_BINARY" not in os.environ,
                        reason="set HEDGESTREAM_BINARY to the hedgestream program")
    @pytest.mark.parametrize("parameters", CONFIGURATIONS, ids=str)
    @pytest.mark.parametrize("seed", range(20))
    def test_command_line_program(self, tmp_path, parameters, seed):
        path = write_file(tmp_path / "g.hgr", make_nets(seed=seed), 600)
        command = [os.environ["HEDGESTREAM_BINARY"], path, str(parameters.get("k", 2)),
                   "-o", tmp_path / "out", "-p", str(parameters.get("num_streams_passes", 5)),
                   "-e", {0.1: "0.001", 10: "0.1", 0: "0"}.get(parameters.get("imbalance"), "0.03")]
        if parameters.get("objective") == "cut_net":
            command.append("--cut")
        capacity = parameters.get("buffer_capacity")
        if capacity is not None:
            command.append(f"--buffer-cap={capacity}" if capacity else "--no-buffer")
        subprocess.run(command, check=True, capture_output=True)
        np.testing.assert_array_equal(
            Decomposition.hyperedge_stream_partition(path, **parameters).assignment,
            np.loadtxt(tmp_path / "out", dtype=np.int32))


class TestHyperedgeStreamPartition:
    @pytest.mark.skipif(sys.platform == "darwin",
                        reason="libc++ orders ties differently than libstdc++")
    def test_same_partition_in_every_build(self):
        """Checksum of a partition that changes if the compiler fuses
        multiplications and additions (see CMakeLists.txt)."""
        nets = make_nets(seed=PLATFORM_SEED)
        assignment = stream(nets, 600, k=8)
        assert assignment.dtype == np.int32
        assert zlib.crc32(assignment.astype("<i4").tobytes()) == PLATFORM_CHECKSUM

    def test_quality(self):
        nets = make_nets()
        r = Decomposition.hyperedge_stream_partition(
            HyperGraph.from_edge_list(nets, num_nodes=600), k=4)
        shuffled = np.random.default_rng(0).permutation(r.assignment)
        assert connectivity(nets, r.assignment) < 0.5 * connectivity(nets, shuffled)

    def test_no_nets(self):
        r = Decomposition.hyperedge_stream_partition(HyperGraph(4, 0), k=2)
        assert np.bincount(r.assignment).tolist() == [2, 2]
        assert Decomposition.hyperedge_stream_partition(HyperGraph(0, 0)).assignment.size == 0

    def test_weights_are_ignored_with_a_warning(self, tmp_path):
        plain = HyperGraph.from_edge_list(SMALL_NETS)
        weighted = HyperGraph.from_edge_list(SMALL_NETS, edge_weights=[5, 1, 1])
        path = tmp_path / "weighted.hgr"
        weighted.to_hmetis(path)
        expected = Decomposition.hyperedge_stream_partition(plain).assignment
        for source in (weighted, path):
            with pytest.warns(UserWarning, match="ignores"):
                r = Decomposition.hyperedge_stream_partition(source)
            np.testing.assert_array_equal(r.assignment, expected)

    @pytest.mark.parametrize("stream_from_disk", [False, True])
    def test_truncated_file(self, tmp_path, stream_from_disk):
        path = tmp_path / "g.hgr"
        path.write_text("3 4\n1 2\n3 4\n")
        with pytest.warns(UserWarning, match="1 more nets"):
            Decomposition.hyperedge_stream_partition(path, stream_from_disk=stream_from_disk)

    @pytest.mark.parametrize("stream_from_disk", [False, True])
    def test_invalid_files(self, tmp_path, stream_from_disk):
        with pytest.raises(RuntimeError, match="cannot open"):
            Decomposition.hyperedge_stream_partition(
                tmp_path / "missing.hgr", stream_from_disk=stream_from_disk)
        path = tmp_path / "g.hgr"
        path.write_text("1 4\n1 5\n")
        with pytest.raises(RuntimeError, match="pin outside"):
            Decomposition.hyperedge_stream_partition(path, stream_from_disk=stream_from_disk)

    @pytest.mark.parametrize("parameters, message", [
        ({"k": 1}, "k must be >= 2"),
        ({"imbalance": -1}, "imbalance must be >= 0"),
        ({"imbalance": float("nan")}, "imbalance must be >= 0"),
        ({"imbalance": float("inf")}, "epsilon"),
        ({"objective": "bad"}, "unknown objective"),
        ({"num_streams_passes": 0}, "num_streams_passes must be >= 1"),
        ({"buffer_capacity": -1}, "buffer capacity"),
    ])
    def test_invalid_parameters(self, parameters, message):
        with pytest.raises(ValueError, match=message):
            Decomposition.hyperedge_stream_partition(
                HyperGraph.from_edge_list(SMALL_NETS), **parameters)


class TestHedgeStreamPartitioner:
    def test_end_pass_is_optional(self):
        partitioner = HedgeStreamPartitioner(6, 3, k=2)
        for net in SMALL_NETS:
            partitioner.add_net(net)
        first = partitioner.get_assignment().assignment
        np.testing.assert_array_equal(partitioner.get_assignment().assignment, first)
        np.testing.assert_array_equal(stream(SMALL_NETS, 6, 1, k=2), first)

    def test_numpy_nets(self):
        nets = [np.array(net) for net in SMALL_NETS]
        np.testing.assert_array_equal(stream(nets, 6), stream(SMALL_NETS, 6))

    @pytest.mark.parametrize("net", [[0, 6], [-1, 0], [7]])
    def test_invalid_node(self, net):
        partitioner = HedgeStreamPartitioner(6, 3)
        with pytest.raises(ValueError, match="is not in"):
            partitioner.add_net(net)

    def test_invalid_parameters(self):
        with pytest.raises(ValueError, match="k must be >= 2"):
            HedgeStreamPartitioner(6, 3, k=1)
        with pytest.raises(ValueError, match="unknown objective"):
            HedgeStreamPartitioner(6, 3, objective="bad")
        with pytest.raises(ValueError, match="at least one vertex"):
            HedgeStreamPartitioner(0, 0)

    @pytest.mark.parametrize("dtype", [np.int32, np.int64, np.uint16, ">i4"])
    def test_array_types(self, dtype):
        nets = make_nets()
        expected = stream(nets, 600, k=8)
        arrays = [np.array(net, dtype=dtype) for net in nets]
        np.testing.assert_array_equal(stream(arrays, 600, k=8), expected)
        strided = [np.repeat(net, 2)[::2] for net in arrays]
        np.testing.assert_array_equal(stream(strided, 600, k=8), expected)
        for batch_size in (1, 7, len(nets)):
            np.testing.assert_array_equal(
                stream_batches(nets, 600, batch_size, dtype, k=8), expected)

    def test_other_sequences(self):
        expected = stream(SMALL_NETS, 6)
        for convert in (tuple, lambda net: [np.int64(v) for v in net]):
            np.testing.assert_array_equal(stream([convert(n) for n in SMALL_NETS], 6), expected)
        for net in ([0, 1.5], [0, None], [0, 2**70], 3, None):
            with pytest.raises(TypeError):
                HedgeStreamPartitioner(6, 3).add_net(net)

    @pytest.mark.parametrize("node", [-1, 6, 2**32])  # 2**32 is 0 in 32 bits
    def test_invalid_node_in_array(self, node):
        partitioner = HedgeStreamPartitioner(6, 3)
        with pytest.raises(ValueError, match="is not in"):
            partitioner.add_net(np.array([1, node]))
        with pytest.raises(ValueError, match="is not in"):
            partitioner.add_nets([0, 2, 4], [0, 1, 2, node])

    @pytest.mark.parametrize("eptr", [[], [-1, 2], [0, 5], [0, 3, 1, 4]], ids=str)
    def test_invalid_offsets(self, eptr):
        with pytest.raises(ValueError, match="eptr"):
            HedgeStreamPartitioner(6, 3).add_nets(eptr, [0, 1, 2, 3])

    def test_invalid_array_shapes_and_types(self):
        partitioner = HedgeStreamPartitioner(6, 3)
        with pytest.raises(TypeError):
            partitioner.add_net(np.array([[0, 1], [2, 3]]))
        with pytest.raises(TypeError):
            partitioner.add_net(np.array([0.0, 1.5]))
        with pytest.raises(TypeError):
            partitioner.add_nets([0, 2], [0.0, 1.5])

    def test_invalid_batch_has_no_effect(self):
        nets = make_nets()
        partitioner = HedgeStreamPartitioner(600, sum(len(net) >= 2 for net in nets), k=8)
        with pytest.raises(ValueError):
            partitioner.add_nets([0, 2, 4], [0, 1, 2, 600])
        partitioner.add_nets([0], [])
        for net in nets:
            partitioner.add_net(net)
        np.testing.assert_array_equal(
            partitioner.get_assignment().assignment, stream(nets, 600, 1, k=8))
