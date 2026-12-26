#include "MpiBonded.h"
#include "openmm/HarmonicAngleForce.h"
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
        owners(system.getNumParticles()), firstInteraction(owners.size(), -1), tasks(system.getNumForces()),
        sendCounts(ranks), recvCounts(ranks), sendOffsets(ranks), recvOffsets(ranks) {
    // Mirror the initial ID blocks, including empty blocks when P > N.
    for (int r = 0; r < ranks; r++)
        fill(owners.begin()+owners.size()*r/ranks, owners.begin()+owners.size()*(r+1)/ranks, r);
    auto add = [&](int anchor, Interaction entry) {
        entry.next = firstInteraction[anchor];
        firstInteraction[anchor] = interactions.size();
        interactions.push_back(entry);
    };
    for (int f = 0; f < system.getNumForces(); f++) {
        const auto& force = system.getForce(f);
        if (const auto* bonds = dynamic_cast<const HarmonicBondForce*>(&force)) {
            for (int i = 0; i < bonds->getNumBonds(); i++) {
                Interaction entry{f, i};
                entry.c = -1;
                bonds->getBondParameters(i, entry.a, entry.b, entry.equilibrium, entry.k);
                add(min(entry.a, entry.b), entry);
            }
        }
        else if (const auto* angles = dynamic_cast<const HarmonicAngleForce*>(&force)) {
            for (int i = 0; i < angles->getNumAngles(); i++) {
                Interaction entry{f, i};
                angles->getAngleParameters(i, entry.a, entry.b, entry.c, entry.equilibrium, entry.k);
                add(entry.b, entry);
            }
        }
    }
}

void MpiBonded::updateOwners(MpiCpuData& data, const vector<MpiCpuData::Particle>& arrivals) {
    // Each migrant arrives at exactly one destination. All ranks need its
    // new owner, but only its destination needs the complete particle state.
    int n = arrivals.size();
    vector<int> counts(data.size), offsets(data.size);
    data.profile.call(MpiProfile::MpiMigrate, MPI_Allgather, &n, 1, MPI_INT, counts.data(), 1, MPI_INT, data.comm);
    exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
    int total = offsets.back()+counts.back();
    if (total == 0)
        return;
    data.diagnostics.bondOwnerUpdates += total;
    vector<int> local(n), moved(total);
    for (int i = 0; i < n; i++)
        local[i] = arrivals[i].id;
    data.profile.call(MpiProfile::MpiMigrate, MPI_Allgatherv, local.data(), n, MPI_INT,
                      moved.data(), counts.data(), offsets.data(), MPI_INT, data.comm);
    for (int r = 0; r < data.size; r++)
        for (int i = 0; i < counts[r]; i++)
            owners[moved[offsets[r]+i]] = r;
    dirty = true;
}

void MpiBonded::buildRoutes(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Routes);
    // Visit only the interactions anchored here. Keep endpoint order for the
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
        for (int j = firstInteraction[p.id]; j != -1; j = interactions[j].next) {
            const auto& entry = interactions[j];
            for (int id : {entry.a, entry.b, entry.c})
                if (id >= 0 && id != p.id && slots.emplace(id, -1).second)
                    requests[owners[id]].push_back(id);
            tasks[entry.force].push_back({j, entry.a, entry.b, entry.c});
        }
    }

    // Requests travel in the opposite direction from coordinates.
    for (int r = 0; r < data.size; r++)
        recvCounts[r] = requests[r].size();
    data.profile.call(MpiProfile::MpiRoutes, MPI_Alltoall, recvCounts.data(), 1, MPI_INT,
                      sendCounts.data(), 1, MPI_INT, data.comm);
    long long sends = accumulate(sendCounts.begin(), sendCounts.end(), 0LL);
    int overflow = sends > numeric_limits<int>::max();
    data.profile.call(MpiProfile::MpiRoutes, MPI_Allreduce, MPI_IN_PLACE, &overflow, 1, MPI_INT, MPI_MAX, data.comm);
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
    data.profile.call(MpiProfile::MpiRoutes, MPI_Alltoallv, ids.data(), recvCounts.data(), recvOffsets.data(), MPI_INT,
                      sendIndices.data(), sendCounts.data(), sendOffsets.data(), MPI_INT, data.comm);
    for (int& id : sendIndices)
        id = slots.at(id);
    for (auto& list : tasks)
        for (auto& task : list) {
            task.a = slots.at(task.a);
            task.b = slots.at(task.b);
            if (task.c >= 0)
                task.c = slots.at(task.c);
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
    MpiProfile::Timer timer(data.profile, MpiProfile::Ghost);
    if (dirty)
        buildRoutes(data);
    for (size_t i = 0; i < sendIndices.size(); i++)
        buffer[i] = data.owned[sendIndices[i]].position;
    if (data.profile.enabled)
        data.profile.ghostVectors += buffer.size();
    data.profile.call(MpiProfile::MpiGhost, MPI_Alltoallv, buffer.data(), sendCounts.data(), sendOffsets.data(), data.vecType,
                      ghostPositions.data(), recvCounts.data(), recvOffsets.data(), data.vecType, data.comm);
    if (includeForces)
        fill(ghostForces.begin(), ghostForces.end(), Vec3());
}

void MpiBonded::compute(MpiCpuData& data, int force, bool periodic, bool includeForces, bool includeEnergy) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Bonded);
    const int n = data.owned.size();
    auto position = [&](int i) -> const Vec3& {
        return i < n ? data.owned[i].position : ghostPositions[i-n];
    };
    auto output = [&](int i) -> Vec3& {
        return i < n ? data.forces[i] : ghostForces[i-n];
    };
    auto displacement = [&](int from, int to) {
        Vec3 d = position(to)-position(from);
        if (periodic)
            for (int k = 0; k < 3; k++) {
                double length = data.box[k][k];
                d[k] -= length*floor(d[k]/length+0.5);
            }
        return d;
    };
    for (const auto& task : tasks[force]) {
        const auto& entry = interactions[task.interaction];
        Vec3 u = displacement(task.a, task.b);
        if (task.c < 0) {
            if (data.recordPairs)
                data.diagnostics.evaluatedBonds.push_back({force, entry.index});
            double r = sqrt(u.dot(u));
            double stretch = r-entry.equilibrium;
            if (includeEnergy)
                data.potential += 0.5*entry.k*stretch*stretch;
            // Match ReferenceHarmonicBondIxn at coincident endpoints.
            if (includeForces && r > 0) {
                Vec3 f = u*(entry.k*stretch/r);
                output(task.a) += f;
                output(task.b) -= f;
            }
            continue;
        }
        if (data.recordPairs)
            data.diagnostics.evaluatedAngles.push_back({force, entry.index});
        // Image each arm toward the center independently, as in ReferenceAngleBondIxn.
        Vec3 v = displacement(task.c, task.b);
        double uu = u.dot(u), vv = v.dot(v);
        if (uu == 0 || vv == 0) {
            // Let finishComputation reject the singular angle collectively
            // after the reverse exchange, even on force-only requests.
            if (includeForces)
                output(task.b)[0] = numeric_limits<double>::quiet_NaN();
            if (includeEnergy)
                data.potential = numeric_limits<double>::quiet_NaN();
            continue;
        }
        double cosine = clamp(u.dot(v)/sqrt(uu*vv), -1.0, 1.0);
        double delta = acos(cosine)-entry.equilibrium;
        if (includeEnergy)
            data.potential += 0.5*entry.k*delta*delta;
        if (includeForces) {
            Vec3 normal = u.cross(v);
            double norm = max(sqrt(normal.dot(normal)), 1e-6);
            Vec3 fa = u.cross(normal)*(entry.k*delta/(uu*norm));
            Vec3 fc = v.cross(normal)*(-entry.k*delta/(vv*norm));
            output(task.a) += fa;
            output(task.b) -= fa+fc;
            output(task.c) += fc;
        }
    }
}

void MpiBonded::returnForces(MpiCpuData& data) {
    MpiProfile::Timer timer(data.profile, MpiProfile::Reverse);
    if (data.profile.enabled)
        data.profile.reverseVectors += ghostForces.size();
    data.profile.call(MpiProfile::MpiReverse, MPI_Alltoallv, ghostForces.data(), recvCounts.data(), recvOffsets.data(), data.vecType,
                      buffer.data(), sendCounts.data(), sendOffsets.data(), data.vecType, data.comm);
    for (size_t i = 0; i < sendIndices.size(); i++)
        data.forces[sendIndices[i]] += buffer[i];
}

namespace {
template<class Kernel, class ForceType>
class HarmonicKernel final : public Kernel {
public:
    explicit HarmonicKernel(const Platform& platform) : Kernel(Kernel::Name(), platform) {}
    void initialize(const System& system, const ForceType& force) override {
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
    void copyParametersToContext(ContextImpl&, const ForceType&, int, int) override {
        throw OpenMMException("MpiCpu requires a new Context for harmonic parameter changes");
    }
private:
    int index;
    bool periodic;
};
}

KernelImpl* OpenMM::createMpiHarmonicBondKernel(const Platform& platform) {
    return new HarmonicKernel<CalcHarmonicBondForceKernel, HarmonicBondForce>(platform);
}

KernelImpl* OpenMM::createMpiHarmonicAngleKernel(const Platform& platform) {
    return new HarmonicKernel<CalcHarmonicAngleForceKernel, HarmonicAngleForce>(platform);
}
