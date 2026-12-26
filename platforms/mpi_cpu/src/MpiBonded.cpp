#include "MpiBonded.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/kernels.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_map>

using namespace OpenMM;
using namespace std;

MpiBonded::MpiBonded(const System& system, int ranks) :
        owners(system.getNumParticles()), firstBond(owners.size(), -1), tasks(system.getNumForces()),
        sendCounts(ranks), recvCounts(ranks), sendOffsets(ranks), recvOffsets(ranks) {
    // Mirror the initial ID blocks, including empty blocks when P > N.
    for (int r = 0; r < ranks; r++)
        fill(owners.begin()+owners.size()*r/ranks, owners.begin()+owners.size()*(r+1)/ranks, r);
    for (int f = 0; f < system.getNumForces(); f++) {
        const auto* force = dynamic_cast<const HarmonicBondForce*>(&system.getForce(f));
        if (force == nullptr)
            continue;
        for (int i = 0; i < force->getNumBonds(); i++) {
            Bond bond;
            bond.force = f;
            bond.index = i;
            force->getBondParameters(i, bond.a, bond.b, bond.length, bond.k);
            int anchor = min(bond.a, bond.b);
            bond.next = firstBond[anchor];
            firstBond[anchor] = bonds.size();
            bonds.push_back(bond);
        }
    }
}

void MpiBonded::updateOwners(MpiCpuData& data, const vector<MpiCpuData::Particle>& arrivals) {
    // Each migrant arrives at exactly one destination. All ranks need its
    // new owner, but only its destination needs the complete particle state.
    int n = arrivals.size();
    vector<int> counts(data.size), offsets(data.size);
    MPI_Allgather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, data.comm);
    exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
    int total = offsets.back()+counts.back();
    if (total == 0)
        return;
    data.diagnostics.bondOwnerUpdates += total;
    vector<int> local(n), moved(total);
    for (int i = 0; i < n; i++)
        local[i] = arrivals[i].id;
    MPI_Allgatherv(local.data(), n, MPI_INT, moved.data(), counts.data(), offsets.data(), MPI_INT, data.comm);
    for (int r = 0; r < data.size; r++)
        for (int i = 0; i < counts[r]; i++)
            owners[moved[offsets[r]+i]] = r;
    dirty = true;
}

void MpiBonded::buildRoutes(MpiCpuData& data) {
    // Visit only the bonds anchored here. Keep endpoint order for the
    // Reference minimum-image convention at exactly half a box length.
    const int n = data.owned.size();
    unordered_map<int, int> slots;
    slots.reserve(n);
    for (int i = 0; i < n; i++)
        slots.emplace(data.owned[i].id, i);
    vector<vector<int>> requests(data.size);
    // Drop storage for the previous domain, which may have been much larger.
    for (auto& list : tasks)
        vector<Task>().swap(list);
    for (const auto& p : data.owned) {
        for (int j = firstBond[p.id]; j != -1; j = bonds[j].next) {
            const auto& bond = bonds[j];
            int other = max(bond.a, bond.b);
            if (slots.emplace(other, -1).second)
                requests[owners[other]].push_back(other);
            tasks[bond.force].push_back({j, bond.a, bond.b});
        }
    }

    // Requests travel in the opposite direction from coordinates.
    for (int r = 0; r < data.size; r++)
        recvCounts[r] = requests[r].size();
    MPI_Alltoall(recvCounts.data(), 1, MPI_INT, sendCounts.data(), 1, MPI_INT, data.comm);
    long long sends = accumulate(sendCounts.begin(), sendCounts.end(), 0LL);
    int overflow = sends > numeric_limits<int>::max();
    MPI_Allreduce(MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_MAX, data.comm);
    if (overflow)
        throw OpenMMException("MpiCpu bonded exchange exceeds the MPI count limit");
    exclusive_scan(sendCounts.begin(), sendCounts.end(), sendOffsets.begin(), 0);
    exclusive_scan(recvCounts.begin(), recvCounts.end(), recvOffsets.begin(), 0);
    vector<int> ids;
    for (const auto& group : requests)
        for (int id : group) {
            slots.at(id) = n+ids.size();
            ids.push_back(id);
        }
    sendIndices = vector<int>(sends);
    MPI_Alltoallv(ids.data(), recvCounts.data(), recvOffsets.data(), MPI_INT,
                  sendIndices.data(), sendCounts.data(), sendOffsets.data(), MPI_INT, data.comm);
    for (int& id : sendIndices)
        id = slots.at(id);
    for (auto& list : tasks)
        for (auto& task : list) {
            task.a = slots.at(task.a);
            task.b = slots.at(task.b);
        }
    buffer = vector<Vec3>(sends);
    ghostPositions = vector<Vec3>(ids.size());
    ghostForces = vector<Vec3>(ids.size());
    data.diagnostics.bondOwnerBytes = owners.capacity()*sizeof(int);
    data.diagnostics.bondGhosts = ids.size();
    data.diagnostics.bondBuilds++;
    dirty = false;
}

void MpiBonded::prepare(MpiCpuData& data, bool includeForces) {
    if (dirty)
        buildRoutes(data);
    for (size_t i = 0; i < sendIndices.size(); i++)
        buffer[i] = data.owned[sendIndices[i]].position;
    MPI_Alltoallv(buffer.data(), sendCounts.data(), sendOffsets.data(), data.vecType,
                  ghostPositions.data(), recvCounts.data(), recvOffsets.data(), data.vecType, data.comm);
    if (includeForces)
        fill(ghostForces.begin(), ghostForces.end(), Vec3());
}

void MpiBonded::compute(MpiCpuData& data, int force, bool periodic, bool includeForces, bool includeEnergy) {
    const int n = data.owned.size();
    auto position = [&](int i) -> const Vec3& {
        return i < n ? data.owned[i].position : ghostPositions[i-n];
    };
    auto output = [&](int i) -> Vec3& {
        return i < n ? data.forces[i] : ghostForces[i-n];
    };
    for (const auto& task : tasks[force]) {
        const auto& bond = bonds[task.bond];
        if (data.recordPairs)
            data.diagnostics.evaluatedBonds.push_back({force, bond.index});
        Vec3 d = position(task.b)-position(task.a);
        if (periodic)
            for (int k = 0; k < 3; k++) {
                double length = data.box[k][k];
                d[k] -= length*floor(d[k]/length+0.5);
            }
        double r = sqrt(d.dot(d));
        double stretch = r-bond.length;
        if (includeEnergy)
            data.potential += 0.5*bond.k*stretch*stretch;
        // Match ReferenceHarmonicBondIxn at coincident endpoints.
        if (includeForces && r > 0) {
            Vec3 f = d*(bond.k*stretch/r);
            output(task.a) += f;
            output(task.b) -= f;
        }
    }
}

void MpiBonded::returnForces(MpiCpuData& data) {
    MPI_Alltoallv(ghostForces.data(), recvCounts.data(), recvOffsets.data(), data.vecType,
                  buffer.data(), sendCounts.data(), sendOffsets.data(), data.vecType, data.comm);
    for (size_t i = 0; i < sendIndices.size(); i++)
        data.forces[sendIndices[i]] += buffer[i];
}

namespace {
class HarmonicKernel final : public CalcHarmonicBondForceKernel {
public:
    explicit HarmonicKernel(const Platform& platform) : CalcHarmonicBondForceKernel(Name(), platform) {}
    void initialize(const System& system, const HarmonicBondForce& force) override {
        for (index = 0; index < system.getNumForces(); index++)
            if (&force == &system.getForce(index))
                break;
        periodic = force.usesPeriodicBoundaryConditions();
    }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        auto& data = *static_cast<MpiCpuData*>(context.getPlatformData());
        data.bonded->compute(data, index, periodic, includeForces, includeEnergy);
        return 0; // One reduction for all selected forces in finishComputation.
    }
    void copyParametersToContext(ContextImpl&, const HarmonicBondForce&, int, int) override {
        throw OpenMMException("MpiCpu requires a new Context for bond parameter changes");
    }
private:
    int index;
    bool periodic;
};
}

KernelImpl* OpenMM::createMpiHarmonicBondKernel(const Platform& platform) {
    return new HarmonicKernel(platform);
}
