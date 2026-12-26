#ifndef OPENMM_MPINEIGHBORLIST_H_
#define OPENMM_MPINEIGHBORLIST_H_

#include "MpiCpuPlatform.h"
#include "MpiExchange.h"
#include <unordered_map>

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
    // The first selected pair term owns the forward transfer for this request.
    // The interval [begin, end) can be evaluated before ghost positions arrive.
    class PositionExchange {
    public:
        explicit PositionExchange(MpiCpuData& data);
        ~PositionExchange() { finish(); }
        PositionExchange(const PositionExchange&) = delete;
        PositionExchange& operator=(const PositionExchange&) = delete;
        void finish();
        size_t begin = 0, end = 0;
    private:
        MpiCpuData& data;
        bool pending = false;
    };
    void returnForces(MpiCpuData& data);
    const std::vector<Pair>& getPairs() const { return pairs; }
    size_t getNumSlots() const { return ids.size(); }
    size_t getGeneration() const { return generation; }
    double getListRadius() const { return radius; }
    double getSnapshotRadius() const { return radius+0.5*skin; }
    // Carry cached exclusions across a repair. Return the start of the new rows.
    size_t remapExclusions(size_t previous, std::vector<size_t>& excluded) const;
    int secondId(int index) const { return ids[index]; }
    Vec3& secondForce(MpiCpuData& data, int index) {
        return index < (int) data.owned.size() ? data.forces[index] : ghostForces[index-data.owned.size()];
    }
    Vec3 displacement(const MpiCpuData& data, const Pair& pair) const;

private:
    using Rows = std::vector<std::vector<int>>;
    using Slots = std::unordered_map<int, int>;
    void initializePeers(MpiCpuData& data);
    void route(const MpiCpuData& data, const Vec3& position, int index, Rows& destinations) const;
    std::vector<int> exchangeIds(MpiCpuData& data, const Rows& exports, std::vector<int>& counts, bool repair);
    void buildSnapshot(MpiCpuData& data);
    bool repairSnapshot(MpiCpuData& data, Slots& oldSlots, std::vector<int>& oldIds);
    void selectActive(MpiCpuData& data, bool rebuilt, bool changed);
    void remapPairs(const std::vector<int>& oldIds, int oldOwned, std::vector<int>& search);
    void appendPairs(const MpiCpuData& data, const std::vector<int>& search);
    struct RetainedRange {
        size_t begin, end, destination;
    };
    const double skin, radius, cellScale;
    bool dirty = true, moved = false;
    bool refresh = false;
    size_t localBegin = 0, localEnd = 0;
    size_t generation = 0;
    std::vector<RetainedRange> retained;
    std::vector<int> peers, recvCounts;
    Rows sendRows;
    MpiExchange countExchange, active;
    std::vector<int> sendIndices, recvIndices;
    std::vector<Vec3> sendBuffer, recvBuffer;
    // Last list's global IDs and unwrapped build coordinates, owned then halo.
    std::vector<int> ids;
    std::vector<Vec3> reference, ghostPositions, ghostForces;
    std::vector<Pair> pairs;
};

} // namespace OpenMM

#endif
