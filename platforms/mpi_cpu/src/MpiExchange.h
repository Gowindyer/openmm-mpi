#ifndef OPENMM_MPIEXCHANGE_H_
#define OPENMM_MPIEXCHANGE_H_

#include "MpiCpuPlatform.h"

namespace OpenMM {

// Only nonempty directed edges take part in a payload transfer. The caller
// establishes matching counts and ordering before installing the schedule.
// All requests complete on the MPI thread, within this Context's communicator.
class MpiExchange {
public:
    enum Tag { Migration = 1, MigrationCounts, BondIds, BondPositions, BondForces, HaloCounts,
               HaloIds, HaloMask, HaloPositions, HaloForces };

    void configure(const std::vector<int>& sendCounts, const std::vector<int>& sendOffsets,
                   const std::vector<int>& recvCounts, const std::vector<int>& recvOffsets,
                   const std::vector<int>& peers = {}) {
        sends.clear();
        receives.clear();
        for (size_t i = 0; i < sendCounts.size(); i++) {
            int rank = peers.empty() ? int(i) : peers[i];
            if (sendCounts[i])
                sends.push_back({rank, sendCounts[i], sendOffsets[i]});
            if (recvCounts[i])
                receives.push_back({rank, recvCounts[i], recvOffsets[i]});
        }
        requests.resize(sends.size()+receives.size());
    }

    size_t outgoing() const { return sends.size(); }
    size_t incoming() const { return receives.size(); }

    template<class T>
    void exchange(MpiCpuData& data, MpiProfile::Phase phase, Tag tag, const T* source, T* target,
                  MPI_Datatype type, bool reverse = false) {
        if (requests.empty())
            return;
        MpiProfile::Timer timer(data.profile, phase);
        int next = 0;
        for (const auto& edge : (reverse ? sends : receives))
            MPI_Irecv(target+edge.offset, edge.count, type, edge.rank, tag, data.comm, &requests[next++]);
        for (const auto& edge : (reverse ? receives : sends))
            MPI_Isend(source+edge.offset, edge.count, type, edge.rank, tag, data.comm, &requests[next++]);
        MPI_Waitall(next, requests.data(), MPI_STATUSES_IGNORE);
        if (data.profile.enabled)
            data.profile.calls += next+1;
    }

private:
    struct Edge {
        int rank, count, offset;
    };
    std::vector<Edge> sends, receives;
    std::vector<MPI_Request> requests;
};

} // namespace OpenMM

#endif
