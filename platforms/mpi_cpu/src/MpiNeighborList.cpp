#include "MpiNeighborList.h"
#include "openmm/OpenMMException.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

using namespace OpenMM;
using namespace std;

namespace {
double wrap(double x, double length) {
    double value = fmod(x, length);
    return value < 0 ? value+length : value;
}

Vec3 minimumImage(const MpiCpuData& data, Vec3 delta) {
    for (int j = 0; j < 3; j++) {
        double length = data.box[j][j];
        delta[j] -= length*round(delta[j]/length);
    }
    return delta;
}

using Cell = array<int, 3>;
struct CellHash {
    size_t operator()(const Cell& c) const {
        return c[0]*73856093u ^ c[1]*19349663u ^ c[2]*83492791u;
    }
};
}

MpiNeighborList::MpiNeighborList(double cutoff, double cellScale) :
        skin(0.2*cutoff), radius(cutoff+skin), cellScale(cellScale) {
}

bool MpiNeighborList::restoreReference(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Neighbors);
    // A short crossing normally promotes a previous ghost. If a particle
    // arrived from outside that snapshot we need a fresh spatial search.
    unordered_map<int, int> slots;
    slots.reserve(ids.size());
    for (int i = 0; i < (int) ids.size(); i++)
        slots.emplace(ids[i], i);
    vector<Vec3> restored(data.owned.size());
    for (size_t i = 0; i < data.owned.size(); i++) {
        auto old = slots.find(data.owned[i].id);
        if (old == slots.end())
            return false;
        restored[i] = reference[old->second];
    }
    reference.swap(restored);
    return true;
}

void MpiNeighborList::buildRoutes(MpiCpuData& data, bool repair) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    // An expanded slab may reach several ranks or wrap to the same rank
    // twice. Enumerate at most one period of destinations for each particle.
    const int size = data.size;
    double length = data.box[0][0];
    // On a repair, an anchor's build coordinate can be up to half a
    // skin outside its current slab. Route partners by build position.
    double reach = (repair ? radius+0.5*skin : radius)/length;
    vector<vector<int>> exports(size);
    for (int i = 0; i < (int) data.owned.size(); i++) {
        double x = wrap(repair ? reference[i][0] : data.owned[i].position[0], length);
        double center = x/length;
        long long first = (long long) floor((center-reach)*size);
        long long last = (long long) floor((center+reach)*size);
        for (long long slab = first; slab <= last && slab < first+size; slab++) {
            int dest = (slab%size+size)%size;
            if (dest != data.rank)
                exports[dest].push_back(i);
        }
    }
    sendCounts.resize(size);
    recvCounts.resize(size);
    sendOffsets.resize(size);
    recvOffsets.resize(size);
    for (int r = 0; r < size; r++)
        sendCounts[r] = exports[r].size();
    data.profile.call(MpiProfile::MpiRoutes, MPI_Alltoall, sendCounts.data(), 1, MPI_INT,
                      recvCounts.data(), 1, MPI_INT, data.comm);
    long long sends = accumulate(sendCounts.begin(), sendCounts.end(), 0LL);
    long long receives = accumulate(recvCounts.begin(), recvCounts.end(), 0LL);
    int overflow = sends > numeric_limits<int>::max() || receives+data.owned.size() > numeric_limits<int>::max();
    data.profile.call(MpiProfile::MpiRoutes, MPI_Allreduce, MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_MAX, data.comm);
    if (overflow)
        throw OpenMMException("MpiCpu halo exceeds the MPI count limit");
    exclusive_scan(sendCounts.begin(), sendCounts.end(), sendOffsets.begin(), 0);
    exclusive_scan(recvCounts.begin(), recvCounts.end(), recvOffsets.begin(), 0);
    sendIndices = vector<int>(sends);
    for (int r = 0; r < size; r++)
        copy(exports[r].begin(), exports[r].end(), sendIndices.begin()+sendOffsets[r]);
    vector<int> exportIds(sends);
    for (size_t i = 0; i < exportIds.size(); i++)
        exportIds[i] = data.owned[sendIndices[i]].id;
    const int n = data.owned.size();
    ids.resize(n+receives);
    for (int i = 0; i < n; i++)
        ids[i] = data.owned[i].id;
    ghostPositions = vector<Vec3>(receives);
    ghostForces = vector<Vec3>(receives);
    data.profile.call(MpiProfile::MpiRoutes, MPI_Alltoallv, exportIds.data(), sendCounts.data(), sendOffsets.data(), MPI_INT,
                      receives ? ids.data()+n : nullptr, recvCounts.data(), recvOffsets.data(), MPI_INT, data.comm);
}

Vec3 MpiNeighborList::displacement(const MpiCpuData& data, const Pair& pair) const {
    const auto& owned = data.owned;
    const Vec3& pos = pair.second < (int) owned.size() ? owned[pair.second].position :
                      ghostPositions[pair.second-owned.size()];
    return minimumImage(data, pos-owned[pair.first].position);
}

void MpiNeighborList::appendPairs(const MpiCpuData& data, const vector<int>& search) {
    if (search.empty())
        return;
    // A sparse periodic grid avoids allocating the entire box on every rank.
    Cell dims, layers;
    for (int j = 0; j < 3; j++) {
        double length = data.box[j][j];
        dims[j] = max(1, int(min(1e8, floor(length/(radius*cellScale)))));
        layers[j] = (int) ceil(radius/(length/dims[j]));
    }
    auto cellOf = [&](const Vec3& position) {
        Cell cell;
        for (int j = 0; j < 3; j++) {
            double length = data.box[j][j];
            cell[j] = min(dims[j]-1, int(wrap(position[j], length)/length*dims[j]));
        }
        return cell;
    };
    unordered_map<Cell, vector<int>, CellHash> cells;
    for (int i = 0; i < (int) reference.size(); i++)
        cells[cellOf(reference[i])].push_back(i);
    for (int i : search) {
        Cell center = cellOf(reference[i]);
        Cell begin, end;
        for (int j = 0; j < 3; j++) {
            begin[j] = center[j]-layers[j]+dims[j];
            end[j] = begin[j]+min(dims[j], 2*layers[j]+1);
        }
        // Cap each axis at one period even when the grid has only one or two cells.
        for (int x = begin[0]; x < end[0]; x++)
            for (int y = begin[1]; y < end[1]; y++)
                for (int z = begin[2]; z < end[2]; z++) {
                    auto it = cells.find({x%dims[0], y%dims[1], z%dims[2]});
                    if (it == cells.end())
                        continue;
                    for (int k : it->second) {
                        if (ids[i] >= ids[k])
                            continue;
                        Vec3 delta = minimumImage(data, reference[k]-reference[i]);
                        if (delta.dot(delta) <= radius*radius)
                            pairs.push_back({i, k});
                    }
                }
    }
}

void MpiNeighborList::remapPairs(const vector<int>& oldIds, int oldOwned, vector<int>& search) {
    const int n = ids.size()-ghostPositions.size();
    if (oldOwned == n && oldIds == ids) {
        retained.push_back({0, pairs.size(), 0});
        return;
    }
    unordered_map<int, int> slots;
    slots.reserve(ids.size());
    for (int i = 0; i < (int) ids.size(); i++)
        slots.emplace(ids[i], i);
    vector<int> remap(oldIds.size(), -1);
    vector<char> incoming(n, true);
    for (int i = 0; i < (int) oldIds.size(); i++) {
        auto it = slots.find(oldIds[i]);
        if (it != slots.end()) {
            remap[i] = it->second;
            if (i < oldOwned && it->second < n)
                incoming[it->second] = false;
        }
    }
    // Compact in place. A retained anchor keeps its entire row in order,
    // including pairs whose second endpoint changed owners.
    size_t write = 0;
    for (size_t i = 0; i < pairs.size(); i++) {
        int a = remap[pairs[i].first];
        if (a < 0 || a >= n)
            continue;
        int b = remap[pairs[i].second];
        if (b < 0) {
            // Defensive fallback for a missing endpoint. The refreshed
            // halo covers the entire build sphere of each local anchor.
            pairs.clear();
            retained.clear();
            search.resize(n);
            iota(search.begin(), search.end(), 0);
            return;
        }
        if (retained.empty() || retained.back().end != i)
            retained.push_back({i, i, write});
        retained.back().end++;
        pairs[write++] = {a, b};
    }
    pairs.resize(write);
    if (pairs.size() < pairs.capacity()/4)
        pairs.shrink_to_fit();
    for (int i = 0; i < n; i++)
        if (incoming[i])
            search.push_back(i);
}

size_t MpiNeighborList::remapExclusions(size_t previous, vector<size_t>& excluded) const {
    // A term skipped by a group mask may have missed multiple generations.
    if (previous+1 != generation || retained.empty()) {
        excluded.clear();
        return 0;
    }
    size_t read = 0, write = 0;
    for (const auto& range : retained) {
        while (read < excluded.size() && excluded[read] < range.end) {
            size_t index = excluded[read++];
            if (index >= range.begin)
                excluded[write++] = range.destination+(index-range.begin);
        }
    }
    excluded.resize(write);
    const auto& last = retained.back();
    return last.destination+(last.end-last.begin);
}

void MpiNeighborList::exchangePositions(MpiCpuData& data, bool frozen) {
    vector<Vec3> positions(sendIndices.size());
    for (size_t i = 0; i < positions.size(); i++)
        positions[i] = frozen ? reference[sendIndices[i]] : data.owned[sendIndices[i]].position;
    if (data.profile.enabled) {
        if (frozen)
            data.profile.referenceVectors += positions.size();
        else
            data.profile.ghostVectors += positions.size();
    }
    data.profile.call(frozen ? MpiProfile::MpiRoutes : MpiProfile::MpiGhost, MPI_Alltoallv,
                      positions.data(), sendCounts.data(), sendOffsets.data(), data.vecType,
                      ghostPositions.data(), recvCounts.data(), recvOffsets.data(), data.vecType, data.comm);
}

void MpiNeighborList::prepare(MpiCpuData& data, bool includeForces) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    enum { Reuse, Repair, Rebuild };
    int action = dirty ? Rebuild : (moved ? Repair : Reuse);
    if (action == Repair && !restoreReference(data))
        action = Rebuild;
    if (action != Rebuild)
        for (size_t i = 0; i < data.owned.size(); i++) {
            Vec3 delta = data.owned[i].position-reference[i];
            if (delta.dot(delta) >= 0.25*skin*skin) {
                action = Rebuild;
                break;
            }
        }
    // A stationary rank may need a different source for a ghost. Agree on
    // the strongest action before changing any communication route.
    data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &action, 1, MPI_INT, MPI_MAX, data.comm);
    if (action != Reuse) {
        const bool repair = action == Repair;
        const int n = data.owned.size(), oldOwned = ids.size()-ghostPositions.size();
        vector<int> oldIds;
        oldIds.swap(ids);
        buildRoutes(data, repair);
        // For a repair search at the original snapshot, never at a mixture
        // of times. For a full build these are already current coordinates.
        exchangePositions(data, repair);
        MpiProfile::Timer build(data.profile, MpiProfile::Neighbors);
        vector<int> search;
        retained.clear();
        if (repair) {
            remapPairs(oldIds, oldOwned, search);
            data.diagnostics.repairs++;
        }
        else {
            reference = vector<Vec3>(ids.size());
            for (int i = 0; i < n; i++)
                reference[i] = data.owned[i].position;
            vector<Pair>().swap(pairs);
            search.resize(n);
            iota(search.begin(), search.end(), 0);
            data.diagnostics.builds++;
        }
        reference.resize(ids.size());
        copy(ghostPositions.begin(), ghostPositions.end(), reference.begin()+n);
        appendPairs(data, search);
        dirty = moved = false;
        generation++;
        data.diagnostics.searchedRows += search.size();
        data.diagnostics.ghosts = ghostPositions.size();
        data.diagnostics.candidates = pairs.size();
    }
    if (action != Rebuild)
        exchangePositions(data, false);
    if (includeForces)
        ghostForces.assign(ghostPositions.size(), Vec3());
}

void MpiNeighborList::returnForces(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Reverse);
    // Reverse the exact exchange, preserving the order within each source rank.
    vector<Vec3> returned(sendIndices.size());
    if (data.profile.enabled)
        data.profile.reverseVectors += ghostForces.size();
    data.profile.call(MpiProfile::MpiReverse, MPI_Alltoallv, ghostForces.data(), recvCounts.data(), recvOffsets.data(), data.vecType,
                      returned.data(), sendCounts.data(), sendOffsets.data(), data.vecType, data.comm);
    for (size_t i = 0; i < returned.size(); i++)
        data.forces[sendIndices[i]] += returned[i];
}
