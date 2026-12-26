#include "MpiNeighborList.h"
#include <algorithm>
#include <cmath>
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

void MpiNeighborList::prepare(MpiCpuData& data, bool includeForces) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    enum { Reuse, Repair, Rebuild };
    int action = dirty ? Rebuild : (moved ? Repair : Reuse);
    Slots oldSlots;
    if (action == Repair) {
        oldSlots.reserve(ids.size());
        for (int i = 0; i < (int) ids.size(); i++)
            oldSlots.emplace(ids[i], i);
    }
    if (action != Rebuild)
        for (size_t i = 0; i < data.owned.size(); i++) {
            size_t slot = i;
            if (moved) {
                auto it = oldSlots.find(data.owned[i].id);
                if (it == oldSlots.end()) {
                    action = Rebuild;
                    break;
                }
                slot = it->second;
            }
            Vec3 delta = data.owned[i].position-reference[slot];
            if (delta.dot(delta) >= 0.25*skin*skin) {
                action = Rebuild;
                break;
            }
        }
    data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &action, 1, MPI_INT, MPI_MAX, data.comm);
    if (action != Reuse) {
        const int oldOwned = ids.size()-ghostPositions.size();
        vector<int> oldIds;
        bool changed = true;
        if (action == Rebuild) {
            buildSnapshot(data);
            data.diagnostics.builds++;
        }
        else {
            changed = repairSnapshot(data, oldSlots, oldIds);
            data.diagnostics.repairs++;
        }
        if (changed) {
            MpiProfile::Timer build(data.profile, MpiProfile::Neighbors);
            vector<int> search;
            retained.clear();
            if (action == Repair)
                remapPairs(oldIds, oldOwned, search);
            else {
                vector<Pair>().swap(pairs);
                search.resize(data.owned.size());
                iota(search.begin(), search.end(), 0);
            }
            appendPairs(data, search);
            generation++;
            data.diagnostics.searchedRows += search.size();
            data.diagnostics.ghosts = ghostPositions.size();
            data.diagnostics.candidates = pairs.size();
        }
        // An unchanged rank can still receive new requests for its exports.
        selectActive(data, action == Rebuild, changed);
        dirty = moved = false;
    }
    // A full snapshot already carried current coordinates. All ranks must
    // agree on deferral, even ranks with only sends or no independent pairs.
    refresh = action != Rebuild && (active.outgoing() || active.incoming());
    if (refresh && !data.overlapHalo) {
        PositionExchange immediate(data);
    }
    if (includeForces)
        ghostForces.assign(ghostPositions.size(), Vec3());
}
