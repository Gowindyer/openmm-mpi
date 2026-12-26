#ifndef OPENMM_MPINEIGHBORLIST_H_
#define OPENMM_MPINEIGHBORLIST_H_

#include "MpiCpuPlatform.h"

namespace OpenMM {

// Indices are valid until the next rebuild.  The second endpoint indexes
// owned particles followed by ghosts, never a replicated array of positions.
class MpiNeighborList {
public:
    struct Pair {
        int first, second;
    };
    MpiNeighborList(double cutoff, double cellScale);
    void invalidate() { dirty = true; }
    void prepare(MpiCpuData& data, bool includeForces);
    void returnForces(MpiCpuData& data);
    const std::vector<Pair>& getPairs() const { return pairs; }
    int secondId(const MpiCpuData& data, int index) const {
        return index < (int) data.owned.size() ? data.owned[index].id : ghostIds[index-data.owned.size()];
    }
    Vec3& secondForce(MpiCpuData& data, int index) {
        return index < (int) data.owned.size() ? data.forces[index] : ghostForces[index-data.owned.size()];
    }
    Vec3 displacement(const MpiCpuData& data, const Pair& pair) const;

private:
    void buildRoutes(const MpiCpuData& data);
    void buildPairs(const MpiCpuData& data);
    const double skin, radius, cellScale;
    bool dirty = true;
    std::vector<int> sendCounts, recvCounts, sendOffsets, recvOffsets, sendIndices, ghostIds;
    std::vector<Vec3> reference, ghostPositions, ghostForces;
    std::vector<Pair> pairs;
};

} // namespace OpenMM

#endif
