#include "MpiNeighborList.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ThreadPool.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

using namespace OpenMM;
using namespace std;

namespace {
vector<int> offsets(const vector<int>& counts) {
    vector<int> result(counts.size());
    exclusive_scan(counts.begin(), counts.end(), result.begin(), 0);
    return result;
}

vector<int> rowSizes(const vector<vector<int>>& rows) {
    vector<int> counts;
    for (const auto& row : rows)
        counts.push_back(row.size());
    return counts;
}
}

void MpiNeighborList::initializePeers(MpiCpuData& data) {
    // A source may itself have moved half a skin from its build position.
    // Reserve a symmetric stencil for count discovery, even on empty ranks.
    double span = (radius+skin)/data.box[0][0]*data.size;
    int layers = min(data.size/2, 1+int(floor(span)));
    peers.clear();
    for (int r = 0; r < data.size; r++) {
        int d = abs(r-data.rank);
        if (!d)
            continue;
        if (data.balance.active()) {
            // The stencil must be symmetric, including across the seam.
            // Thin slabs can reach past several other ranks.
            int a = min(r, data.rank), b = max(r, data.rank);
            double direct = data.balance.boundary(b)-data.balance.boundary(a+1);
            double wrap = 1-data.balance.boundary(b+1)+data.balance.boundary(a);
            if (min(direct, wrap) <= (radius+skin)/data.box[0][0]+8*numeric_limits<double>::epsilon())
                peers.push_back(r);
        }
        else if (min(d, data.size-d) <= layers)
            peers.push_back(r);
    }
    vector<int> counts(peers.size(), 1), indices(peers.size());
    iota(indices.begin(), indices.end(), 0);
    countExchange.configure(counts, indices, counts, indices, peers);
    data.diagnostics.haloPeers = peers.size();
}

// The set of slabs that store an ID depends only on the frozen coordinate.
// Any anchor can cross up to half a skin before the next full search. Cover
// its entire buffered search sphere even in its new slab. The extra slots
// cost one snapshot transfer and need no per-step traffic unless referenced.
void MpiNeighborList::route(const MpiCpuData& data, const Vec3& position, int index, Rows& destinations) const {
    double length = data.box[0][0];
    double x = fmod(position[0], length);
    if (x < 0)
        x += length;
    double reach = getSnapshotRadius()/length;
    auto slabAt = [&](double fraction) -> long long {
        if (!data.balance.active())
            return (long long) floor(fraction*data.size);
        long long period = (long long) floor(fraction);
        return period*data.size+data.balance.slab(fraction-period);
    };
    long long first = slabAt(x/length-reach);
    long long last = slabAt(x/length+reach);
    for (long long slab = first; slab <= last && slab < first+data.size; slab++) {
        int dest = (slab%data.size+data.size)%data.size;
        if (dest != data.rank) {
            auto it = lower_bound(peers.begin(), peers.end(), dest);
            if (it == peers.end() || *it != dest)
                throw OpenMMException("MpiCpu snapshot outside halo stencil");
            destinations[it-peers.begin()].push_back(index);
        }
    }
}

vector<int> MpiNeighborList::exchangeIds(MpiCpuData& data, const Rows& exports, vector<int>& counts, bool repair) {
    vector<int> sends = rowSizes(exports);
    counts.resize(peers.size());
    countExchange.exchange(data, MpiProfile::MpiRoutes, MpiExchange::HaloCounts,
                           sends.data(), counts.data(), MPI_INT);
    long long nsend = accumulate(sends.begin(), sends.end(), 0LL);
    long long nrecv = accumulate(counts.begin(), counts.end(), 0LL);
    // During repair the old routes plus the additions bound the final
    // export count. The snapshot itself stores each global ID at most once.
    // Use a rank-independent bound even for unequal stencil degrees.
    int bound = data.balance.active() ? data.size-1 : int(peers.size());
    if (2LL*data.count*bound > numeric_limits<int>::max()) {
        long long limit = nsend;
        if (repair)
            for (const auto& row : sendRows)
                limit += row.size();
        int overflow = max(limit, nrecv) > numeric_limits<int>::max();
        data.profile.call(MpiProfile::MpiRoutes, MPI_Allreduce, MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_MAX, data.comm);
        if (overflow)
            throw OpenMMException("MpiCpu halo exceeds the MPI count limit");
    }
    vector<int> outgoing, incoming(nrecv);
    outgoing.reserve(nsend);
    for (const auto& row : exports)
        for (int i : row)
            outgoing.push_back(data.owned[i].id);
    MpiExchange exchange;
    exchange.configure(sends, offsets(sends), counts, offsets(counts), peers);
    exchange.exchange(data, MpiProfile::MpiRoutes, MpiExchange::HaloIds, outgoing.data(), incoming.data(), MPI_INT);
    if (data.profile.enabled)
        data.profile.haloIds += outgoing.size();
    return incoming;
}

void MpiNeighborList::buildSnapshot(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    if (generation == 0 || data.balance.active())
        initializePeers(data);
    sendRows = Rows(peers.size());
    int n = data.owned.size();
    for (int i = 0; i < n; i++)
        route(data, data.owned[i].position, i, sendRows);
    auto incoming = exchangeIds(data, sendRows, recvCounts, false);
    ids.resize(n);
    reference.resize(n);
    for (int i = 0; i < n; i++) {
        ids[i] = data.owned[i].id;
        reference[i] = data.owned[i].position;
    }
    ids.insert(ids.end(), incoming.begin(), incoming.end());
    auto counts = rowSizes(sendRows);
    MpiExchange snapshot;
    snapshot.configure(counts, offsets(counts), recvCounts, offsets(recvCounts), peers);
    vector<Vec3> positions;
    positions.reserve(accumulate(counts.begin(), counts.end(), 0));
    for (const auto& row : sendRows)
        for (int i : row)
            positions.push_back(reference[i]);
    ghostPositions.resize(incoming.size());
    snapshot.exchange(data, MpiProfile::MpiGhost, MpiExchange::HaloPositions, positions.data(),
                      ghostPositions.data(), data.vecType);
    reference.insert(reference.end(), ghostPositions.begin(), ghostPositions.end());
    if (data.profile.enabled) {
        data.profile.ghostVectors += positions.size();
        data.profile.haloMessages += snapshot.outgoing();
    }
}

// A new owner announces only promoted IDs to the other holders of each
// frozen slot. The old owner and all observers already have the coordinates.
// Both ends compact their old per-peer order before appending promotions.
bool MpiNeighborList::repairSnapshot(MpiCpuData& data, Slots& oldSlots, vector<int>& oldIds) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    const int oldOwned = ids.size()-ghostPositions.size(), n = data.owned.size();
    Rows additions(peers.size());
    if (moved)
        for (int i = 0; i < n; i++) {
            int slot = oldSlots.at(data.owned[i].id);
            if (slot >= oldOwned)
                route(data, reference[slot], i, additions);
        }
    vector<int> counts;
    auto incoming = exchangeIds(data, additions, counts, true);
    if (!moved && incoming.empty())
        return false;
    if (!moved)
        for (int i = 0; i < (int) ids.size(); i++)
            oldSlots.emplace(ids[i], i);
    vector<int> local(oldOwned, -1);
    vector<char> changed(ids.size());
    vector<int> nextIds;
    vector<Vec3> nextReference;
    nextIds.reserve(ids.size());
    nextReference.reserve(ids.size());
    auto append = [&](int slot) {
        nextIds.push_back(ids[slot]);
        nextReference.push_back(reference[slot]);
    };
    for (int i = 0; i < n; i++) {
        int slot = oldSlots.at(data.owned[i].id);
        if (slot < oldOwned)
            local[slot] = i;
        changed[slot] = true;
        append(slot);
    }
    for (int id : incoming)
        changed[oldSlots.at(id)] = true;
    int start = oldOwned, in = 0;
    for (size_t p = 0; p < peers.size(); p++) {
        auto& row = sendRows[p];
        size_t kept = 0;
        for (int i : row)
            if (local[i] >= 0)
                row[kept++] = local[i];
        row.resize(kept);
        row.insert(row.end(), additions[p].begin(), additions[p].end());
        int end = start+recvCounts[p];
        int before = nextIds.size();
        for (; start < end; start++)
            if (!changed[start])
                append(start);
        for (int j = 0; j < counts[p]; j++)
            append(oldSlots.at(incoming[in++]));
        recvCounts[p] = int(nextIds.size())-before;
    }
    ids.swap(nextIds);
    oldIds.swap(nextIds);
    reference.swap(nextReference);
    ghostPositions.resize(ids.size()-n);
    return true;
}

void MpiNeighborList::selectActive(MpiCpuData& data, bool rebuilt, bool changed) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    // Keep every buffered candidate, including currently out-of-cutoff
    // partners and terms omitted by the current force group mask.
    const int n = data.owned.size();
    vector<unsigned char> used(ghostPositions.size());
    if (changed) {
        // Find a contiguous run of owned pairs during the existing scan.
        // Leave the list and its cached exclusion indices in their original
        // order. Bound the initial work to one normal chunk per worker.
        localBegin = localEnd = 0;
        size_t start = 0;
        const size_t limit = size_t(4096)*(data.pool ? data.pool->getNumThreads() : 1);
        auto consider = [&](size_t stop) {
            if (stop-start > localEnd-localBegin && localEnd-localBegin < limit) {
                localBegin = start;
                localEnd = min(stop, start+limit);
            }
        };
        for (size_t i = 0; i < pairs.size(); i++) {
            if (pairs[i].second >= n) {
                used[pairs[i].second-n] = 1;
                consider(i);
                start = i+1;
            }
        }
        consider(pairs.size());
    }
    else {
        for (int slot : recvIndices)
            used[slot] = 1;
    }
    auto counts = rowSizes(sendRows);
    vector<unsigned char> requested(accumulate(counts.begin(), counts.end(), 0));
    MpiExchange mask;
    mask.configure(recvCounts, offsets(recvCounts), counts, offsets(counts), peers);
    mask.exchange(data, MpiProfile::MpiRoutes, MpiExchange::HaloMask, used.data(), requested.data(), MPI_UNSIGNED_CHAR);
    sendIndices.clear();
    recvIndices.clear();
    vector<int> sends(peers.size()), receives(peers.size());
    int out = 0, in = 0;
    for (size_t p = 0; p < peers.size(); p++) {
        for (int i : sendRows[p])
            if (requested[out++]) {
                sendIndices.push_back(i);
                sends[p]++;
            }
        for (int j = 0; j < recvCounts[p]; j++, in++)
            if (used[in]) {
                recvIndices.push_back(in);
                receives[p]++;
            }
    }
    active.configure(sends, offsets(sends), receives, offsets(receives), peers);
    sendBuffer.resize(sendIndices.size());
    recvBuffer.resize(recvIndices.size());
    data.diagnostics.activeGhosts = recvIndices.size();
    if (data.profile.enabled) {
        data.profile.haloMaskBytes += used.size();
        if (rebuilt)
            data.profile.snapshotExtraVectors += requested.size()-sendIndices.size();
    }
}

MpiNeighborList::PositionExchange::PositionExchange(MpiCpuData& data) : data(data) {
    auto& list = *data.neighbors;
    if (!list.refresh)
        return;
    list.refresh = false;
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    for (size_t i = 0; i < list.sendIndices.size(); i++)
        list.sendBuffer[i] = data.owned[list.sendIndices[i]].position;
    {
        MpiProfile::Timer mpi(data.profile, MpiProfile::MpiGhost);
        list.active.post(data, MpiExchange::HaloPositions, list.sendBuffer.data(), list.recvBuffer.data(), data.vecType);
    }
    pending = true;
    if (data.overlapHalo && list.localBegin != list.localEnd) {
        begin = list.localBegin;
        end = list.localEnd;
    }
    if (data.profile.enabled) {
        data.profile.ghostVectors += list.sendIndices.size();
        data.profile.haloMessages += list.active.outgoing();
        data.profile.haloRefreshes++;
        data.profile.overlapSteps += end > begin;
        data.profile.earlyCandidates += end-begin;
    }
    if (begin == end)
        finish();
}

void MpiNeighborList::PositionExchange::finish() {
    if (!pending)
        return;
    auto& list = *data.neighbors;
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    double before = data.profile.seconds[MpiProfile::MpiGhost];
    {
        MpiProfile::Timer mpi(data.profile, MpiProfile::MpiGhost);
        list.active.wait(data);
    }
    if (data.profile.enabled)
        data.profile.haloWait += data.profile.seconds[MpiProfile::MpiGhost]-before;
    for (size_t i = 0; i < list.recvIndices.size(); i++)
        list.ghostPositions[list.recvIndices[i]] = list.recvBuffer[i];
    pending = false;
}

void MpiNeighborList::returnForces(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Reverse);
    for (size_t i = 0; i < recvIndices.size(); i++)
        recvBuffer[i] = ghostForces[recvIndices[i]];
    active.exchange(data, MpiProfile::MpiReverse, MpiExchange::HaloForces, recvBuffer.data(), sendBuffer.data(), data.vecType, true);
    for (size_t i = 0; i < sendIndices.size(); i++)
        data.forces[sendIndices[i]] += sendBuffer[i];
    if (data.profile.enabled) {
        data.profile.reverseVectors += recvIndices.size();
        data.profile.haloMessages += active.incoming();
    }
}
