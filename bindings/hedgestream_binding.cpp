/**
 * hedgestream_binding.cpp: pybind11 binding for HedgeStream, streaming
 * hypergraph partitioning in the hyperedge-stream model.
 *
 * Links the HedgeStream library; no part of the algorithm is implemented here.
 * All interfaces (hypergraph in memory, hMETIS file, net by net) feed the nets
 * to the same hedgestream::Partitioner in the same way as the command line
 * program, so they compute bit-identical partitions.
 */

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "hedgestream/dispatch.hpp"
#include "hedgestream/hmetis_reader.hpp"
#include "hedgestream/partition_io.hpp"
#include "hedgestream/partitioner.hpp"

namespace py = pybind11;
namespace hs = hedgestream;

using IntArray = py::array_t<std::int32_t, py::array::c_style | py::array::forcecast>;
using OffsetArray = py::array_t<std::int64_t, py::array::c_style | py::array::forcecast>;


/* ── hedgestream::Partitioner with its template parameters erased ── */

class AnyPartitioner {
public:
    virtual ~AnyPartitioner() = default;
    virtual void begin_pass() = 0;
    virtual void add_net(hs::PinSpan net) = 0;
    virtual void end_pass() = 0;
    virtual std::vector<hs::BlockIndex> partition() const = 0;
};

template <typename PartitionerT>
class PartitionerOf final : public AnyPartitioner {
public:
    explicit PartitionerOf(const hs::Config& config) : partitioner_(config) {}
    void begin_pass() override { partitioner_.begin_pass(); }
    void add_net(hs::PinSpan net) override { partitioner_.add_net(net); }
    void end_pass() override { partitioner_.end_pass(); }
    std::vector<hs::BlockIndex> partition() const override {
        std::vector<hs::BlockIndex> blocks = hs::extract_partition(partitioner_);
        hs::assign_isolated_vertices(blocks, partitioner_.block_sizes());
        return blocks;
    }

private:
    PartitionerT partitioner_;
};

/* The same objectives as the options --conn and --cut of the program. */
static hs::Objective parse_objective(const std::string& objective) {
    if (objective == "connectivity") return hs::Objective::Connectivity;
    if (objective == "cut_net") return hs::Objective::CutSquared;
    throw std::invalid_argument("unknown objective '" + objective +
                                "'. Choose from: connectivity, cut_net");
}

static std::unique_ptr<AnyPartitioner> make_partitioner(std::int32_t num_nodes,
                                                        std::int64_t num_nets, std::int32_t k,
                                                        double epsilon,
                                                        const std::string& objective,
                                                        std::int32_t buffer_capacity) {
    hs::Config config;
    config.num_vertices = num_nodes;
    config.num_blocks = k;
    config.num_nets = num_nets;
    config.epsilon = epsilon;
    config.use_buffer = buffer_capacity != 0; /* 0: the option --no-buffer */
    config.buffer_capacity = buffer_capacity;
    hs::validate(config);
    std::unique_ptr<AnyPartitioner> partitioner;
    hs::with_block_id_type(k, [&](auto block_id) {
        hs::with_objective_policy(parse_objective(objective), [&](auto policy) {
            using PartitionerT =
                hs::Partitioner<typename decltype(block_id)::type, typename decltype(policy)::type>;
            partitioner = std::make_unique<PartitionerOf<PartitionerT>>(config);
        });
    });
    return partitioner;
}

static IntArray to_numpy(const std::vector<hs::BlockIndex>& blocks) {
    return IntArray(static_cast<py::ssize_t>(blocks.size()), blocks.data());
}

/* The kernel does not check pins, it would write out of bounds. */
static void check_pins(hs::PinSpan net, std::int32_t num_nodes) {
    for (const hs::VertexId v : net)
        if (v < 0 || v >= num_nodes)
            throw std::invalid_argument("node " + std::to_string(v) + " is not in [0, " +
                                        std::to_string(num_nodes) + ")");
}


/* ── Hypergraph in memory ── */

static IntArray partition_csr(const OffsetArray& eptr, const IntArray& everts,
                              std::int32_t num_nodes, std::int32_t k, double epsilon,
                              const std::string& objective, int num_passes,
                              std::int32_t buffer_capacity) {
    const std::int64_t* offsets = eptr.data();
    const std::int32_t* pins = everts.data();
    const std::int64_t num_edges = eptr.size() - 1;
    std::vector<hs::BlockIndex> blocks;
    {
        py::gil_scoped_release release;
        const auto net = [&](std::int64_t e) {
            return hs::PinSpan{pins + offsets[e],
                               static_cast<std::int32_t>(offsets[e + 1] - offsets[e])};
        };
        /* Like the reader of HedgeStream, ignore nets with fewer than two pins. */
        std::int64_t num_nets = 0;
        for (std::int64_t e = 0; e < num_edges; ++e) {
            check_pins(net(e), num_nodes);
            if (net(e).size() >= 2) ++num_nets;
        }
        const auto partitioner =
            make_partitioner(num_nodes, num_nets, k, epsilon, objective, buffer_capacity);
        for (int pass = 0; pass < num_passes; ++pass) {
            partitioner->begin_pass();
            for (std::int64_t e = 0; e < num_edges; ++e)
                if (net(e).size() >= 2) partitioner->add_net(net(e));
            partitioner->end_pass();
        }
        blocks = partitioner->partition();
    }
    return to_numpy(blocks);
}


/* ── hMETIS file, read in chunks of bounded size in every pass ── */

static py::tuple partition_file(const std::string& path, std::int32_t k, double epsilon,
                                const std::string& objective, int num_passes,
                                std::int32_t buffer_capacity) {
    constexpr std::int64_t kMaxChunkNets = 4096;
    constexpr std::int64_t kMaxChunkPins = std::int64_t{1} << 20;
    std::vector<hs::BlockIndex> blocks;
    std::int64_t num_missing_nets = 0;
    bool weighted = false;
    {
        py::gil_scoped_release release;
        hs::HmetisReader reader(path);
        const std::int32_t num_nodes = reader.header().num_vertices;
        weighted = reader.header().format != 0;
        const auto partitioner =
            make_partitioner(num_nodes, reader.count_nets(), k, epsilon, objective,
                             buffer_capacity);
        hs::Hypergraph chunk(num_nodes);
        for (int pass = 0; pass < num_passes; ++pass) {
            partitioner->begin_pass();
            reader.rewind();
            bool more = true;
            while (more) {
                more = reader.read_chunk(chunk, kMaxChunkNets, kMaxChunkPins);
                for (const hs::PinSpan net : chunk) partitioner->add_net(net);
            }
            partitioner->end_pass();
        }
        num_missing_nets = reader.num_missing_nets();
        blocks = partitioner->partition();
    }
    return py::make_tuple(to_numpy(blocks), num_missing_nets, weighted);
}


/* ── True streaming: nets arrive one by one, only the bounded buffer stores some ── */

class StreamingPartitioner {
public:
    StreamingPartitioner(std::int32_t num_nodes, std::int64_t num_nets, std::int32_t k,
                         double epsilon, const std::string& objective,
                         std::int32_t buffer_capacity)
        : num_nodes_(num_nodes),
          partitioner_(make_partitioner(num_nodes, num_nets, k, epsilon, objective,
                                        buffer_capacity)) {}

    void add_net(const std::vector<std::int32_t>& pins) {
        const hs::PinSpan net{pins.data(), static_cast<std::int32_t>(pins.size())};
        check_pins(net, num_nodes_);
        if (net.size() < 2) return;
        if (!in_pass_) partitioner_->begin_pass();
        in_pass_ = true;
        partitioner_->add_net(net);
    }

    void end_pass() {
        if (in_pass_) partitioner_->end_pass();
        in_pass_ = false;
    }

    IntArray get_assignment() {
        end_pass();
        return to_numpy(partitioner_->partition());
    }

private:
    std::int32_t num_nodes_;
    bool in_pass_ = false;
    std::unique_ptr<AnyPartitioner> partitioner_;
};


PYBIND11_MODULE(_hedgestream, m) {
    m.doc() = "HedgeStream: hypergraph partitioning in the hyperedge-stream model";

    m.def("partition_csr", &partition_csr, py::arg("eptr"), py::arg("everts"),
          py::arg("num_nodes"), py::arg("k"), py::arg("epsilon"), py::arg("objective"),
          py::arg("num_passes"), py::arg("buffer_capacity"),
          "Partition a hypergraph given by its edge-to-vertex CSR arrays.");
    m.def("partition_file", &partition_file, py::arg("path"), py::arg("k"), py::arg("epsilon"),
          py::arg("objective"), py::arg("num_passes"), py::arg("buffer_capacity"),
          "Partition an hMETIS file without loading it. Returns (assignment, number of nets "
          "missing at the end of the file, whether the file has weights).");

    py::class_<StreamingPartitioner>(m, "HedgeStreamPartitioner")
        .def(py::init<std::int32_t, std::int64_t, std::int32_t, double, const std::string&,
                      std::int32_t>(),
             py::arg("num_nodes"), py::arg("num_nets"), py::arg("k"), py::arg("epsilon"),
             py::arg("objective"), py::arg("buffer_capacity"))
        .def("add_net", &StreamingPartitioner::add_net, py::arg("nodes"))
        .def("end_pass", &StreamingPartitioner::end_pass)
        .def("get_assignment", &StreamingPartitioner::get_assignment);
}
