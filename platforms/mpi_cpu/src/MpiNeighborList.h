#ifndef OPENMM_MPINEIGHBORLIST_H_
#define OPENMM_MPINEIGHBORLIST_H_

#include "MpiCpuPlatform.h"

namespace OpenMM {

// Indices are valid until the next rebuild or ownership change. The second endpoint indexes
// owned particles followed by ghosts, never a replicated array of positions.
class MpiNeighborList {
public:
    struct Pair {
        int first, second;
    };
    MpiNeighborList(double cutoff, double cellScale);
    void invalidate() { dirty = true; }
    void ownershipChanged() { moved = true; }
    void prepare(MpiCpuData& data, bool includeForces);
    void returnForces(MpiCpuData& data);
    const std::vector<Pair>& getPairs() const { return pairs; }
    size_t getNumSlots() const { return ids.size(); }
    size_t getGeneration() const { return generation; }
    // Carry cached exclusions across a repair. Return the start of the new rows.
    size_t remapExclusions(size_t previous, std::vector<size_t>& excluded) const;
    int secondId(int index) const { return ids[index]; }
    Vec3& secondForce(MpiCpuData& data, int index) {
        return index < (int) data.owned.size() ? data.forces[index] : ghostForces[index-data.owned.size()];
    }
    Vec3 displacement(const MpiCpuData& data, const Pair& pair) const;

private:
    bool restoreReference(MpiCpuData& data);
    void buildRoutes(MpiCpuData& data, bool repair);
    void exchangePositions(MpiCpuData& data, bool frozen);
    void remapPairs(const std::vector<int>& oldIds, int oldOwned, std::vector<int>& search);
    void appendPairs(const MpiCpuData& data, const std::vector<int>& search);
    struct RetainedRange {
        size_t begin, end, destination;
    };
    const double skin, radius, cellScale;
    bool dirty = true, moved = false;
    size_t generation = 0;
    std::vector<RetainedRange> retained;
    std::vector<int> sendCounts, recvCounts, sendOffsets, recvOffsets, sendIndices;
    // Last list's global IDs and unwrapped build coordinates, owned then halo.
    std::vector<int> ids;
    std::vector<Vec3> reference, ghostPositions, ghostForces;
    std::vector<Pair> pairs;
};

} // namespace OpenMM

#endif
