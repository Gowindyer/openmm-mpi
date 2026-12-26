#ifndef OPENMM_MPIBONDED_H_
#define OPENMM_MPIBONDED_H_

#include "MpiCpuPlatform.h"
#include "MpiExchange.h"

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
    struct Interaction {
        int force, index, a, b, c, next; // c = -1 for a bond
        double equilibrium, k;
    };
    struct Task {
        int interaction, a, b, c;
    };
    void buildRoutes(MpiCpuData& data);

    // Anchor on the lower bond ID or the center of an angle. Only tasks
    // and coordinate/force buffers are local.
    std::vector<int> owners, firstInteraction;
    std::vector<Interaction> interactions;
    std::vector<std::vector<Task>> tasks;
    bool dirty = true;
    MpiExchange exchange;
    std::vector<int> sendCounts, recvCounts, sendOffsets, recvOffsets, sendIndices;
    std::vector<Vec3> ghostPositions, ghostForces, buffer;
};

KernelImpl* createMpiHarmonicBondKernel(const Platform& platform);
KernelImpl* createMpiHarmonicAngleKernel(const Platform& platform);

} // namespace OpenMM

#endif
