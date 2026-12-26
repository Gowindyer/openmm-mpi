#ifndef OPENMM_MPIBONDED_H_
#define OPENMM_MPIBONDED_H_

#include "MpiCpuPlatform.h"

namespace OpenMM {

class KernelImpl;

// Bonded endpoints are located by topology, independently of cutoff halos.
// All harmonic force objects share one request per remote ID on a rank.
class MpiBonded {
public:
    MpiBonded(const System& system, int ranks);
    void updateOwners(MpiCpuData& data, const std::vector<MpiCpuData::Particle>& arrivals);
    void prepare(MpiCpuData& data, bool includeForces);
    void compute(MpiCpuData& data, int force, bool periodic, bool includeForces, bool includeEnergy);
    void returnForces(MpiCpuData& data);

private:
    struct Bond {
        int force, index, a, b, next;
        double length, k;
    };
    struct Task {
        int bond, a, b;
    };
    void buildRoutes(MpiCpuData& data);

    // Replicated integer directory and immutable topology, indexed by the
    // lower global ID. Only tasks and coordinate/force buffers are local.
    std::vector<int> owners, firstBond;
    std::vector<Bond> bonds;
    std::vector<std::vector<Task>> tasks;
    bool dirty = true;
    std::vector<int> sendCounts, recvCounts, sendOffsets, recvOffsets, sendIndices;
    std::vector<Vec3> ghostPositions, ghostForces, buffer;
};

KernelImpl* createMpiHarmonicBondKernel(const Platform& platform);

} // namespace OpenMM

#endif
