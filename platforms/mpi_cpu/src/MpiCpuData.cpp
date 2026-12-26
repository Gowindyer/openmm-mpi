#include "MpiCpuPlatform.h"
#include "MpiBonded.h"
#include "MpiExchange.h"
#include "MpiNeighborList.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/internal/ThreadPool.h"
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <type_traits>

using namespace OpenMM;
using namespace std;

double MpiCpuData::parseCellScale(const string& value) {
    if (value == "0.5")
        return 0.5;
    if (value == "1")
        return 1;
    if (value == "2")
        return 2;
    return 0;
}

MpiCpuData::MpiCpuData(const System& system, const string& cellScale, int numThreads) :
        count(system.getNumParticles()), cellScale(cellScale), threads(to_string(numThreads)) {
    MPI_Comm_dup(MPI_COMM_WORLD, &comm);
    MPI_Comm_rank(comm, &rank);
    MPI_Comm_size(comm, &size);
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    double cutoff = 0;
    for (int i = 0; i < system.getNumForces(); i++) {
        const Force& force = system.getForce(i);
        if (const auto* term = dynamic_cast<const CustomNonbondedForce*>(&force)) {
            cutoff = max(cutoff, term->getCutoffDistance());
            neighborGroups |= 1u<<force.getForceGroup();
        }
        else if (dynamic_cast<const HarmonicBondForce*>(&force) || dynamic_cast<const HarmonicAngleForce*>(&force))
            bondedGroups |= 1u<<force.getForceGroup();
    }
    if (cutoff > 0) {
        neighbors = make_unique<MpiNeighborList>(cutoff, parseCellScale(cellScale));
        if (numThreads > 1) {
            pool = make_unique<ThreadPool>(numThreads);
            workerForces.resize(numThreads);
        }
        diagnostics.workerPairs.resize(numThreads);
    }
    if (bondedGroups)
        bonded = make_unique<MpiBonded>(system, size);

    static_assert(sizeof(Vec3) == 3*sizeof(double) && is_standard_layout<Vec3>::value);
    static_assert(is_standard_layout<Particle>::value);
    MPI_Type_contiguous(3, MPI_DOUBLE, &vecType);
    MPI_Type_commit(&vecType);
    MPI_Datatype fields[] = {MPI_INT, vecType, vecType}, raw;
    int lengths[] = {1, 1, 1};
    MPI_Aint offsets[] = {offsetof(Particle, id), offsetof(Particle, position), offsetof(Particle, velocity)};
    MPI_Type_create_struct(3, lengths, offsets, fields, &raw);
    MPI_Type_create_resized(raw, 0, sizeof(Particle), &particleType);
    MPI_Type_commit(&particleType);
    MPI_Type_free(&raw);

    // Before positions are available, distribute IDs evenly.  This also lets
    // callers set velocities first.  Value initialization gives zero velocities.
    int start = (long long) rank*count/size;
    int end = (long long) (rank+1)*count/size;
    owned.resize(end-start);
    for (int i = start; i < end; i++)
        owned[i-start].id = i;
}

MpiCpuData::~MpiCpuData() {
    int finalized;
    MPI_Finalized(&finalized);
    if (!finalized) {
        MPI_Type_free(&particleType);
        MPI_Type_free(&vecType);
        MPI_Comm_free(&comm);
    }
}

namespace {
vector<int> displacements(const vector<int>& counts) {
    vector<int> offsets(counts.size());
    exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
    return offsets;
}

// Only rank zero holds the packed ID order for an explicit state transfer.
struct Transfer {
    vector<int> counts, offsets, ids;

    Transfer(const MpiCpuData& data) {
        int n = data.owned.size();
        if (data.rank == 0) {
            counts.resize(data.size);
            ids.resize(data.count);
        }
        MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, data.comm);
        offsets = displacements(counts);
        vector<int> local(n);
        for (int i = 0; i < n; i++)
            local[i] = data.owned[i].id;
        MPI_Gatherv(local.data(), n, MPI_INT, ids.data(), counts.data(), offsets.data(), MPI_INT, 0, data.comm);
    }
};
}

void MpiCpuData::setField(const vector<Vec3>& values, Vec3 Particle::*field) {
    // Rank zero supplies the authoritative input.  Accept full arrays on all
    // ranks for callers that already use the ordinary OpenMM setter API.
    int invalid = values.size() != (size_t) count && (rank == 0 || !values.empty());
    if (rank == 0 && !invalid) {
        for (const auto& v : values)
            for (int j = 0; j < 3; j++)
                if (!isfinite(v[j]))
                    invalid = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm);
    if (invalid)
        throw OpenMMException("MpiCpu requires one finite vector per particle on root and empty or full arrays elsewhere");
    Transfer transfer(*this);
    vector<Vec3> packed(transfer.ids.size()), local(owned.size());
    for (size_t i = 0; i < packed.size(); i++)
        packed[i] = values[transfer.ids[i]];
    MPI_Scatterv(packed.data(), transfer.counts.data(), transfer.offsets.data(), vecType,
                 local.data(), (int) local.size(), vecType, 0, comm);
    for (size_t i = 0; i < local.size(); i++)
        owned[i].*field = local[i];
    if (field == &Particle::position) {
        if (balance.active())
            balance.reset(*this);
        if (neighbors)
            neighbors->invalidate();
        migrate();
    }
}

void MpiCpuData::getField(vector<Vec3>& values, Vec3 Particle::*field) const {
    vector<Vec3> local(owned.size());
    for (size_t i = 0; i < local.size(); i++)
        local[i] = owned[i].*field;
    gather(values, local);
}

void MpiCpuData::gather(vector<Vec3>& values, const vector<Vec3>& local) const {
    Transfer transfer(*this);
    vector<Vec3> packed(transfer.ids.size());
    MPI_Gatherv(local.data(), (int) local.size(), vecType, packed.data(), transfer.counts.data(),
                transfer.offsets.data(), vecType, 0, comm);
    values.resize(packed.size());
    for (size_t i = 0; i < packed.size(); i++)
        values[transfer.ids[i]] = packed[i];
}

int MpiCpuData::owner(double x) const {
    // Use the wrapped coordinate only for ownership.  Keep unwrapped positions for output.
    double wrapped = fmod(x, box[0][0]);
    if (wrapped < 0)
        wrapped += box[0][0];
    if (balance.active())
        return balance.slab(wrapped/box[0][0]);
    return min(size-1, int((wrapped/box[0][0])*size));
}

void MpiCpuData::migrate() {
    if (size == 1)
        return;
    MpiProfile::Timer timer(profile, MpiProfile::Migrate);
    // Skip both the particle payload and the bonded directory when no ID
    // moved. A jump beyond the ring can occur on setPositions or a long step.
    enum { Stationary, Adjacent, Distant };
    int mode = Stationary;
    const int left = rank ? rank-1 : size-1, right = (rank+1)%size;
    vector<int> sendCounts(size), recvCounts(size);
    for (const auto& p : owned) {
        int dest = owner(p.position[0]);
        if (dest != rank) {
            sendCounts[dest]++;
            if (dest != left && dest != right)
                mode = Distant;
            else if (mode == Stationary)
                mode = Adjacent;
        }
    }
    profile.call(MpiProfile::MpiMigrate, MPI_Allreduce, MPI_IN_PLACE, &mode, 1, MPI_INT, MPI_MAX, comm);
    if (mode == Stationary)
        return;
    if (profile.enabled)
        profile.migrationWindows++;
    MpiExchange exchange;
    if (mode == Adjacent) {
        vector<int> counts(size), offsets(size);
        counts[left] = counts[right] = 1;
        offsets[left] = left;
        offsets[right] = right;
        exchange.configure(counts, offsets, counts, offsets);
        exchange.exchange(*this, MpiProfile::MpiMigrate, MpiExchange::MigrationCounts,
                          sendCounts.data(), recvCounts.data(), MPI_INT);
    }
    else
        profile.call(MpiProfile::MpiMigrate, MPI_Alltoall, sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, comm);
    auto sendOffsets = displacements(sendCounts);
    auto recvOffsets = displacements(recvCounts);
    int outgoing = sendOffsets.back()+sendCounts.back();
    int incoming = recvOffsets.back()+recvCounts.back();
    vector<Particle> send(outgoing), recv(incoming);
    auto next = sendOffsets;
    for (const auto& p : owned) {
        int dest = owner(p.position[0]);
        if (dest != rank)
            send[next[dest]++] = p;
    }
    if (profile.enabled)
        profile.migrants += outgoing;
    exchange.configure(sendCounts, sendOffsets, recvCounts, recvOffsets);
    exchange.exchange(*this, MpiProfile::MpiMigrate, MpiExchange::Migration, send.data(), recv.data(), particleType);
    // A move between two other ranks can change this rank's bonded routes.
    if (bonded)
        bonded->updateOwners(*this, recv);
    if (outgoing || incoming) {
        if (neighbors)
            neighbors->ownershipChanged();
        // Release the old allocation even if a previously dense rank becomes empty.
        vector<Particle> updated;
        updated.reserve(owned.size()-outgoing+incoming);
        for (const auto& p : owned)
            if (owner(p.position[0]) == rank)
                updated.push_back(p);
        updated.insert(updated.end(), recv.begin(), recv.end());
        owned.swap(updated);
        vector<Vec3>().swap(forces);
    }
}
