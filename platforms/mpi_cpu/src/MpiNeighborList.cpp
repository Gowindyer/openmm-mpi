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

void MpiNeighborList::buildRoutes(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    // An expanded slab may reach several ranks or wrap to the same rank
    // twice. Enumerate at most one period of destinations for each particle.
    const int size = data.size;
    double length = data.box[0][0];
    vector<vector<int>> exports(size);
    for (int i = 0; i < (int) data.owned.size(); i++) {
        double x = wrap(data.owned[i].position[0], length);
        double center = x/length, reach = radius/length;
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
    vector<int> ids(sends);
    for (size_t i = 0; i < ids.size(); i++)
        ids[i] = data.owned[sendIndices[i]].id;
    ghostIds = vector<int>(receives);
    ghostPositions = vector<Vec3>(receives);
    ghostForces = vector<Vec3>(receives);
    data.profile.call(MpiProfile::MpiRoutes, MPI_Alltoallv, ids.data(), sendCounts.data(), sendOffsets.data(), MPI_INT,
                      ghostIds.data(), recvCounts.data(), recvOffsets.data(), MPI_INT, data.comm);
}

Vec3 MpiNeighborList::displacement(const MpiCpuData& data, const Pair& pair) const {
    const auto& owned = data.owned;
    const Vec3& pos = pair.second < (int) owned.size() ? owned[pair.second].position :
                      ghostPositions[pair.second-owned.size()];
    Vec3 delta = pos-owned[pair.first].position;
    for (int j = 0; j < 3; j++) {
        double length = data.box[j][j];
        delta[j] -= length*round(delta[j]/length);
    }
    return delta;
}

void MpiNeighborList::buildPairs(const MpiCpuData& data) {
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
    int n = data.owned.size();
    for (int i = 0; i < n; i++)
        cells[cellOf(data.owned[i].position)].push_back(i);
    for (int i = 0; i < (int) ghostPositions.size(); i++)
        cells[cellOf(ghostPositions[i])].push_back(n+i);
    vector<Pair> next;
    for (int i = 0; i < n; i++) {
        Cell center = cellOf(data.owned[i].position);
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
                        if (data.owned[i].id >= secondId(data, k))
                            continue;
                        Vec3 delta = displacement(data, {i, k});
                        if (delta.dot(delta) <= radius*radius)
                            next.push_back({i, k});
                    }
                }
    }
    pairs.swap(next);
}

void MpiNeighborList::prepare(MpiCpuData& data, bool includeForces) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    int rebuild = dirty;
    if (!dirty)
        for (size_t i = 0; i < data.owned.size(); i++) {
            Vec3 delta = data.owned[i].position-reference[i];
            if (delta.dot(delta) >= 0.25*skin*skin) {
                rebuild = 1;
                break;
            }
        }
    data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &rebuild, 1, MPI_INT, MPI_MAX, data.comm);
    if (rebuild)
        buildRoutes(data);
    vector<Vec3> positions(sendIndices.size());
    for (size_t i = 0; i < positions.size(); i++)
        positions[i] = data.owned[sendIndices[i]].position;
    if (data.profile.enabled)
        data.profile.ghostVectors += positions.size();
    data.profile.call(MpiProfile::MpiGhost, MPI_Alltoallv, positions.data(), sendCounts.data(), sendOffsets.data(), data.vecType,
                      ghostPositions.data(), recvCounts.data(), recvOffsets.data(), data.vecType, data.comm);
    if (rebuild) {
        MpiProfile::Timer build(data.profile, MpiProfile::Neighbors);
        buildPairs(data);
        reference = vector<Vec3>(data.owned.size());
        for (size_t i = 0; i < reference.size(); i++)
            reference[i] = data.owned[i].position;
        dirty = false;
        data.diagnostics.builds++;
        data.diagnostics.ghosts = ghostIds.size();
        data.diagnostics.candidates = pairs.size();
    }
    if (includeForces)
        ghostForces.assign(ghostIds.size(), Vec3());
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
