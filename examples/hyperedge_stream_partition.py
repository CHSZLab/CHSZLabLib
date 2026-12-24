"""Hypergraph partitioning in the hyperedge-stream model using HedgeStream."""
import sys
from chszlablib import Decomposition, HedgeStreamPartitioner, read_hmetis

# Stream the file from disk, the hypergraph is never loaded
for objective in Decomposition.HEDGESTREAM_OBJECTIVES:
    result = Decomposition.hyperedge_stream_partition(sys.argv[1], k=4, objective=objective,
                                                      stream_from_disk=True)
    print(f"Objective: {objective}")
    print(f"  Assignment: {result.assignment}")

# True streaming: nets arrive one by one, here in a single pass without buffer
hg = read_hmetis(sys.argv[1])
nets = [hg.everts[hg.eptr[e]:hg.eptr[e + 1]] for e in range(hg.num_edges)]
hp = HedgeStreamPartitioner(hg.num_nodes, sum(len(net) >= 2 for net in nets), k=4,
                            buffer_capacity=0)
for net in nets:
    hp.add_net(net)
print(f"Net by net: {hp.get_assignment().assignment}")
