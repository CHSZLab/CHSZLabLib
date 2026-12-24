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
template <typename Int>
static void check_pins(const Int* begin, const Int* end, std::int32_t num_nodes) {
    for (const Int* v = begin; v != end; ++v)
        if (*v < 0 || *v >= num_nodes)
            throw std::invalid_argument("node " + std::to_string(*v) + " is not in [0, " +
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
            check_pins(net(e).begin(), net(e).end(), num_nodes);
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


/* ── hMETIS file: loaded once, or read in chunks of bounded size in every pass ── */

static py::tuple partition_file(const std::string& path, std::int32_t k, double epsilon,
                                const std::string& objective, int num_passes,
                                std::int32_t buffer_capacity, bool stream) {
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
        hs::Hypergraph nets(num_nodes); /* the whole hypergraph, or one chunk */
        if (!stream) nets = reader.read_all();
        const auto partitioner =
            make_partitioner(num_nodes, stream ? reader.count_nets() : nets.num_nets(), k, epsilon,
                             objective, buffer_capacity);
        for (int pass = 0; pass < num_passes; ++pass) {
            partitioner->begin_pass();
            if (stream) reader.rewind();
            bool more = true;
            while (more) {
                more = stream && reader.read_chunk(nets, kMaxChunkNets, kMaxChunkPins);
                for (const hs::PinSpan net : nets) partitioner->add_net(net);
            }
            partitioner->end_pass();
        }
        num_missing_nets = reader.num_missing_nets();
        blocks = partitioner->partition();
    }
    return py::make_tuple(to_numpy(blocks), num_missing_nets, weighted);
}


/* ── True streaming: nets arrive one by one or in batches and are not stored ── */

class StreamingPartitioner {
public:
    StreamingPartitioner(std::int32_t num_nodes, std::int64_t num_nets, std::int32_t k,
                         double epsilon, const std::string& objective,
                         std::int32_t buffer_capacity)
        : num_nodes_(num_nodes),
          partitioner_(make_partitioner(num_nodes, num_nets, k, epsilon, objective,
                                        buffer_capacity)) {}

    /* One function instead of overloads: trying the overloads for every net is slow. */
    void add_net(const py::object& nodes) {
        if (py::isinstance<py::array>(nodes)) {
            const auto array = py::reinterpret_borrow<py::array>(nodes);
            if (array.ndim() != 1) throw py::type_error("a net must be one-dimensional");
            if (add_array<std::int32_t>(array) || add_array<std::int64_t>(array)) return;
        } else if (read_integers(nodes.ptr())) {
            add_checked(nodes_.data(), nodes_.data() + nodes_.size());
            return;
        }
        py::detail::make_caster<std::vector<std::int32_t>> caster;
        if (!caster.load(nodes, true)) throw py::type_error("a net must be a sequence of integers");
        const auto& converted = py::detail::cast_op<const std::vector<std::int32_t>&>(caster);
        add_checked(converted.data(), converted.data() + converted.size());
    }

    /* Net i of the batch is everts[eptr[i]:eptr[i + 1]]. An invalid batch has no effect. */
    template <typename Int>
    void add_nets(const py::array_t<std::int64_t, py::array::c_style>& eptr,
                  const py::array_t<Int, py::array::c_style>& everts) {
        if (eptr.ndim() != 1 || everts.ndim() != 1)
            throw py::type_error("eptr and everts must be one-dimensional");
        if (eptr.size() == 0) throw std::invalid_argument("eptr must not be empty");
        const std::int64_t* offsets = eptr.data();
        const std::int64_t num_nets = eptr.size() - 1;
        if (offsets[0] < 0 || offsets[num_nets] > everts.size() ||
            !std::is_sorted(offsets, offsets + num_nets + 1))
            throw std::invalid_argument("eptr must be non-decreasing offsets into everts");
        const Int* pins = everts.data();
        check_pins(pins + offsets[0], pins + offsets[num_nets], num_nodes_);
        for (std::int64_t e = 0; e < num_nets; ++e)
            process(pins + offsets[e], pins + offsets[e + 1]);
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
    /* Reads the memory of a contiguous array of this type; returns false for other arrays. */
    template <typename Int>
    bool add_array(const py::array& array) {
        const py::dtype type = array.dtype();
        const bool readable = type.kind() == 'i' && type.itemsize() == sizeof(Int) &&
                              type.byteorder() == '=' &&
                              (array.flags() & py::array::c_style) != 0;
        if (!readable) return false;
        const Int* data = static_cast<const Int*>(array.data());
        add_checked(data, data + array.size());
        return true;
    }

    /* Copies a list or tuple of Python integers to nodes_; returns false for anything else. */
    bool read_integers(PyObject* sequence) {
        if (!PyList_CheckExact(sequence) && !PyTuple_CheckExact(sequence)) return false;
        const Py_ssize_t size = PySequence_Fast_GET_SIZE(sequence);
        PyObject** items = PySequence_Fast_ITEMS(sequence);
        nodes_.resize(static_cast<std::size_t>(size));
        for (Py_ssize_t i = 0; i < size; ++i) {
            int overflow = 0;
            if (!PyLong_CheckExact(items[i])) return false;
            nodes_[static_cast<std::size_t>(i)] = PyLong_AsLongLongAndOverflow(items[i], &overflow);
            if (overflow != 0) return false;
        }
        return true;
    }

    template <typename Int>
    void add_checked(const Int* begin, const Int* end) {
        check_pins(begin, end, num_nodes_);
        process(begin, end);
    }

    void process(const std::int32_t* begin, const std::int32_t* end) {
        if (end - begin < 2) return;
        if (!in_pass_) partitioner_->begin_pass();
        in_pass_ = true;
        partitioner_->add_net(hs::PinSpan{begin, static_cast<std::int32_t>(end - begin)});
    }

    /* The nodes are already checked, so they fit into 32 bits. */
    void process(const std::int64_t* begin, const std::int64_t* end) {
        narrowed_.resize(static_cast<std::size_t>(end - begin));
        std::transform(begin, end, narrowed_.begin(),
                       [](std::int64_t v) { return static_cast<std::int32_t>(v); });
        process(narrowed_.data(), narrowed_.data() + narrowed_.size());
    }

    std::int32_t num_nodes_;
    bool in_pass_ = false;
    std::vector<std::int64_t> nodes_;     // of the current net, reused to avoid allocations
    std::vector<std::int32_t> narrowed_;  // the same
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
          py::arg("stream"),
          "Partition an hMETIS file, optionally without loading it. Returns (assignment, nets "
          "missing at the end of the file, whether the file has weights).");

    py::class_<StreamingPartitioner>(m, "HedgeStreamPartitioner")
        .def(py::init<std::int32_t, std::int64_t, std::int32_t, double, const std::string&,
                      std::int32_t>(),
             py::arg("num_nodes"), py::arg("num_nets"), py::arg("k"), py::arg("epsilon"),
             py::arg("objective"), py::arg("buffer_capacity"))
        .def("add_net", &StreamingPartitioner::add_net, py::arg("nodes"))
        .def("add_nets", &StreamingPartitioner::add_nets<std::int32_t>,
             py::arg("eptr").noconvert(), py::arg("everts").noconvert())
        .def("add_nets", &StreamingPartitioner::add_nets<std::int64_t>,
             py::arg("eptr").noconvert(), py::arg("everts").noconvert())
        .def("end_pass", &StreamingPartitioner::end_pass)
        .def("get_assignment", &StreamingPartitioner::get_assignment);
}
