#include "MpiTestUtils.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include <algorithm>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

// Use the original topology and the current owned IDs, independently of
// the directory and task lists in MpiBonded. Preserve repeated bonds.
void verifyBonds(MpiCpuPlatform& platform, const Context& context, int groups) {
    const System& system = context.getSystem();
    auto ids = platform.getOwnedIds(context);
    set<int> owned(ids.begin(), ids.end()), remote;
    vector<array<int, 2>> expected;
    int total = 0;
    bool active = false;
    for (int f = 0; f < system.getNumForces(); f++) {
        auto* term = dynamic_cast<const HarmonicBondForce*>(&system.getForce(f));
        if (!term)
            continue;
        bool selected = groups & (1u<<term->getForceGroup());
        active |= selected;
        if (selected)
            total += term->getNumBonds();
        for (int i = 0; i < term->getNumBonds(); i++) {
            int a, b;
            double length, k;
            term->getBondParameters(i, a, b, length, k);
            if (owned.count(min(a, b))) {
                if (selected)
                    expected.push_back({f, i});
                if (!owned.count(max(a, b)))
                    remote.insert(max(a, b));
            }
        }
    }
    const auto& stats = platform.getPairDiagnostics(context);
    auto actual = stats.evaluatedBonds;
    sort(actual.begin(), actual.end());
    int results[] = {int(actual.size()), actual != expected || (active && stats.bondGhosts != int(remote.size()))};
    MPI_Allreduce(MPI_IN_PLACE, results, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (results[0] != total || results[1])
        throw runtime_error("Incorrect bond ownership, multiplicity or remote endpoint count");
}

namespace {
void check(bool ok, const string& message) {
    if (!ok)
        throw runtime_error(message);
}

void testMotion(MpiCpuPlatform& platform, int rank, int size, bool mixed) {
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(12, 0, 0), Vec3(0, 8, 0), Vec3(0, 0, 8));
    for (int i = 0; i < 4; i++)
        system.addParticle(1.5+i);
    auto* periodic = new HarmonicBondForce();
    system.addForce(periodic);
    periodic->setForceGroup(1);
    periodic->setUsesPeriodicBoundaryConditions(true);
    periodic->addBond(2, 0, 1.5, 2.5);
    periodic->addBond(0, 2, 0.8, 1.25); // Distinct topology entry, same endpoints.
    periodic->addBond(1, 2, 0.9, 0.4);
    periodic->addBond(0, 3, 0.4, 0.6);
    auto* direct = new HarmonicBondForce();
    system.addForce(direct);
    direct->setForceGroup(2);
    direct->addBond(2, 0, 1.2, 0.9);
    direct->addBond(2, 3, 0.2, 0.8);
    if (mixed) {
        auto* term = new CustomNonbondedForce("0.5*r^2");
        system.addForce(term);
        term->setForceGroup(3);
        term->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
        term->setCutoffDistance(0.9);
        for (int i = 0; i < 4; i++)
            term->addParticle({});
    }
    VerletIntegrator verlet(0.001), referenceVerlet(0.001), cpuVerlet(0.001);
    Context mpi(system, verlet, platform);
    platform.recordPairs(mpi, true);
    unique_ptr<Context> reference, cpu;
    vector<Vec3> positions, velocities;
    if (rank == 0) {
        // Particle 2 lies far outside the 1.08 nm cutoff halo of rank 0.
        // It crosses the x=8 boundary for three ranks. Particle 3 wraps
        // at x=12 for all multi-rank runs.
        positions = {{0.3, 0, 0}, {0.65, 0, 0}, {8.001, 0, 0}, {11.999, 0, 0}};
        velocities = {{}, {}, {-2, 0, 0}, {2, 0, 0}};
        reference.reset(new Context(system, referenceVerlet, Platform::getPlatformByName("Reference")));
        cpu.reset(new Context(system, cpuVerlet, Platform::getPlatformByName("CPU"), {{"Threads", "1"}}));
        for (Context* other : {reference.get(), cpu.get()}) {
            other->setPositions(positions);
            other->setVelocities(velocities);
        }
    }
    mpi.setPositions(positions);
    mpi.setVelocities(velocities);
    const int fields = State::Positions | State::Velocities | State::Forces | State::Energy;
    auto verify = [&](int groups) {
        auto state = mpi.getState(fields, false, groups);
        verifyBonds(platform, mpi, groups);
        if (rank == 0) {
            compareState(state, reference->getState(fields, false, groups), 1e-10);
            compareState(state, cpu->getState(fields, false, groups), 5e-5);
        }
    };
    for (int groups : {2, 4, 8, 0, -1})
        verify(groups);
    check(platform.getPairDiagnostics(mpi).bondBuilds == 1, "Rebuilt routes on group change");
    for (int step = 0; step < 12; step++) {
        verlet.step(1);
        if (rank == 0) {
            referenceVerlet.step(1);
            cpuVerlet.step(1);
        }
        verify(-1);
    }
    check(platform.getPairDiagnostics(mpi).bondBuilds == (size > 1 ? 2 : 1), "Incorrect route reuse after migration");
    // Reassign the anchor across multiple domains, then test coincident
    // endpoints and the signed half-box tie with reversed endpoint order.
    if (rank == 0) {
        positions = {{11, 0, 0}, {5, 0, 0}, {5, 0, 0}, {11.3, 0, 0}};
        reference->setPositions(positions);
        cpu->setPositions(positions);
    }
    mpi.setPositions(positions);
    verify(2);
    verify(4);
    direct->setBondParameters(0, 2, 0, 0.1, 3.0);
    bool failed = false;
    try {
        direct->updateParametersInContext(mpi);
    }
    catch (const OpenMMException& error) {
        failed = string(error.what()).find("new Context") != string::npos;
    }
    check(failed, "In-place bond updates must be rejected");
    verify(4);
}

void testRemoteMigration(MpiCpuPlatform& platform, int rank, int size) {
    // The anchor stays on rank zero while its partner moves between two
    // other ranks for P >= 3. The observer must still invalidate its route.
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(12, 0, 0), Vec3(0, 8, 0), Vec3(0, 0, 8));
    system.addParticle(1);
    system.addParticle(1);
    auto* bond = new HarmonicBondForce();
    system.addForce(bond);
    bond->addBond(0, 1, 1, 1);
    VerletIntegrator verlet(0.001);
    Context context(system, verlet, platform);
    platform.recordPairs(context, true);
    vector<Vec3> positions;
    const auto& stats = platform.getPairDiagnostics(context);
    size_t initialUpdates = 0;
    for (double x : {5.0, 9.0, 9.5}) {
        if (rank == 0)
            positions = {{0.25, 0, 0}, {x, 0, 0}};
        context.setPositions(positions);
        if (x == 5)
            initialUpdates = stats.bondOwnerUpdates;
        auto inactive = context.getState(State::Forces, false, 0);
        check(stats.evaluatedBonds.empty(), "Masked bond was evaluated");
        auto active = context.getState(State::Forces);
        verifyBonds(platform, context, 1);
        bool moved = size > 1 && x != 5;
        check(stats.bondBuilds == (moved ? 2 : 1), "Stale or redundant remote bond route");
        check(stats.bondOwnerUpdates == initialUpdates+int(moved), "Wrong number of changed owners");
        if (rank == 0) {
            check(inactive.getForces()[0] == Vec3() && inactive.getForces()[1] == Vec3(), "Stale masked force");
            Vec3 f(x-1.25, 0, 0);
            check(active.getForces()[0] == f && active.getForces()[1] == -f, "Remote endpoint force mismatch");
        }
    }
}

void testBondPreflight(MpiCpuPlatform& platform, int rank, int size) {
    auto reject = [&](int second, double length, double k, bool periodic, int group, const string& reason) {
        System system;
        system.addParticle(1);
        system.addParticle(1);
        auto* force = new HarmonicBondForce();
        system.addForce(force);
        if (rank == size-1) {
            force->addBond(0, second, length, k);
            force->setUsesPeriodicBoundaryConditions(periodic);
            force->setForceGroup(group);
        }
        else
            force->addBond(0, 1, 1, 2);
        VerletIntegrator verlet(0.001);
        int failed = 0;
        try {
            Context mpi(system, verlet, platform);
        }
        catch (const OpenMMException& e) {
            failed = string(e.what()).find(reason) != string::npos;
        }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        check(failed == size, "Expected collective bond preflight rejection: "+reason);
    };
    reject(2, 1, 2, false, 0, "particle index");
    reject(1, -1, 2, false, 0, "parameters");
    reject(1, 1, numeric_limits<double>::quiet_NaN(), false, 0, "parameters");
    if (size > 1) {
        reject(1, 1, 3, false, 0, "differ");
        reject(1, 1, 2, true, 0, "differ");
        reject(1, 1, 2, false, 1, "differ");
    }
}
}

void testMpiBonds(MpiCpuPlatform& platform, int rank, int size) {
    testBondPreflight(platform, rank, size);
    testRemoteMigration(platform, rank, size);
    testMotion(platform, rank, size, false);
    testMotion(platform, rank, size, true);
}
