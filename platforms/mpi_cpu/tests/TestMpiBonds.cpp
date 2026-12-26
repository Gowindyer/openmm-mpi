#include "MpiTestUtils.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <set>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

// Use the original topology and the current owned IDs, independently of
// the directory and task lists in MpiBonded. Count the union of remote
// endpoints across all groups, but only expect selected tasks to execute.
void verifyBonded(MpiCpuPlatform& platform, const Context& context, int groups) {
    const System& system = context.getSystem();
    auto ids = platform.getOwnedIds(context);
    set<int> owned(ids.begin(), ids.end()), remote;
    vector<array<int, 2>> expectedBonds, expectedAngles;
    int total = 0;
    bool active = false;
    for (int f = 0; f < system.getNumForces(); f++) {
        auto* bonds = dynamic_cast<const HarmonicBondForce*>(&system.getForce(f));
        auto* angles = dynamic_cast<const HarmonicAngleForce*>(&system.getForce(f));
        if (!bonds && !angles)
            continue;
        bool selected = groups & (1u<<system.getForce(f).getForceGroup());
        active |= selected;
        int count = bonds ? bonds->getNumBonds() : angles->getNumAngles();
        if (selected)
            total += count;
        for (int i = 0; i < count; i++) {
            int a, b, c;
            double equilibrium, k;
            if (bonds) {
                bonds->getBondParameters(i, a, b, equilibrium, k);
                if (owned.count(min(a, b))) {
                    if (selected)
                        expectedBonds.push_back({f, i});
                    if (!owned.count(max(a, b)))
                        remote.insert(max(a, b));
                }
            }
            else {
                angles->getAngleParameters(i, a, b, c, equilibrium, k);
                if (owned.count(b)) {
                    if (selected)
                        expectedAngles.push_back({f, i});
                    for (int id : {a, c})
                        if (!owned.count(id))
                            remote.insert(id);
                }
            }
        }
    }
    const auto& stats = platform.getPairDiagnostics(context);
    auto bonds = stats.evaluatedBonds, angles = stats.evaluatedAngles;
    sort(bonds.begin(), bonds.end());
    sort(angles.begin(), angles.end());
    int results[] = {int(bonds.size()+angles.size()), bonds != expectedBonds || angles != expectedAngles ||
                    (active && stats.bondGhosts != int(remote.size()))};
    MPI_Allreduce(MPI_IN_PLACE, results, 2, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    if (results[0] != total || results[1])
        throw runtime_error("Incorrect bonded ownership, multiplicity or remote endpoint count");
}

namespace {
void check(bool ok, const string& message) {
    if (!ok)
        throw runtime_error(message);
}

// All tasks are anchored in one unsplittable bin. Check the exact weights
// with remote endpoints and ensure the improvement guard rejects a move.
void testBondedBalance(MpiCpuPlatform& platform, int rank, int size) {
    if (size == 1)
        return;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(6, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 4));
    vector<Vec3> pos;
    for (int i = 0; i < 4*size; i++) {
        system.addParticle(1);
        if (rank == 0)
            pos.emplace_back((i/4+0.4)*6/size, i%4, 1);
    }
    auto* bonds = new HarmonicBondForce();
    system.addForce(bonds);
    bonds->setForceGroup(1);
    for (int i = 0; i < 12; i++)
        bonds->addBond(5, 0, 1.2, 0.5);
    auto* angles = new HarmonicAngleForce();
    system.addForce(angles);
    angles->setForceGroup(2);
    for (int i = 0; i < 20; i++)
        angles->addAngle(4, 2, 7, 1.1, 0.5);
    VerletIntegrator verlet(0.0001);
    Context mpi(system, verlet, platform, {{"LoadBalance", "PairWork"}, {"BalanceInterval", "1"}});
    mpi.setPositions(pos);
    for (int mask : {-1, 2, 4}) {
        verlet.setIntegrationForceGroups(mask);
        verlet.step(1);
        const auto& d = platform.getPairDiagnostics(mpi);
        int tasks = (mask & 2 ? 12 : 0)+(mask & 4 ? 20 : 0);
        double expected = (4+tasks)*double(size)/(4*size+tasks);
        check(abs(d.imbalanceBefore-expected) < 1e-12 && d.imbalanceAfter == d.imbalanceBefore &&
              d.rebalances == 0, "Incorrect bonded weight or unnecessary repartition");
    }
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
        auto* angles = new HarmonicAngleForce();
        system.addForce(angles);
        angles->setForceGroup(4);
        angles->setUsesPeriodicBoundaryConditions(true);
        // Share the remote endpoint of bond (0, 2) beyond the cutoff halo.
        angles->addAngle(2, 0, 3, 1.2, 0.7);
        angles->addAngle(0, 3, 2, 1.5, 0.5);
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
        if (mixed) {
            positions[2][1] = 0.7;
            positions[3][2] = 0.3;
        }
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
        verifyBonded(platform, mpi, groups);
        if (rank == 0) {
            compareState(state, reference->getState(fields, false, groups), 1e-10);
            compareState(state, cpu->getState(fields, false, groups), 5e-5);
        }
    };
    for (int groups : {2, 4, 8, 16, 0, -1})
        verify(groups);
    check(platform.getPairDiagnostics(mpi).bondBuilds == 1, "Rebuilt routes on group change");
    for (int step = 0; step < 12; step++) {
        // Two separate windows check that no counters leak across a restart.
        if (step < 2)
            platform.startProfiling(mpi);
        verlet.step(1);
        if (step < 2) {
            auto p = platform.stopProfiling(mpi);
            const auto& stats = platform.getPairDiagnostics(mpi);
            check(p.calls > 0 && p.pairs == stats.evaluated.size(), "Incorrect profiled interaction count");
            unsigned long long totals[] = {p.ghostVectors, p.reverseVectors, p.migrants};
            MPI_Allreduce(MPI_IN_PLACE, totals, 3, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            check(totals[0] == totals[1], "Unmatched forward and reverse payloads");
            check((totals[0] != 0) == (size > 1), "Unexpected remote payload");
            check((totals[2] != 0) == (size > 1 && step == 0), "Incorrect profiled migration count");
        }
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
        verifyBonded(platform, context, 1);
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

void testAngles(MpiCpuPlatform& platform, int rank, int size) {
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(12, 0, 0), Vec3(0, 8, 0), Vec3(0, 0, 8));
    for (int i = 0; i < 3; i++)
        system.addParticle(1+i);
    auto* periodic = new HarmonicAngleForce();
    system.addForce(periodic);
    periodic->setForceGroup(1);
    periodic->setUsesPeriodicBoundaryConditions(true);
    periodic->addAngle(0, 1, 2, 1.1, 2.5);
    periodic->addAngle(2, 1, 0, 0.8, 1.5);
    auto* direct = new HarmonicAngleForce();
    system.addForce(direct);
    direct->setForceGroup(2);
    direct->addAngle(0, 1, 2, 2.2, 0.9);
    VerletIntegrator verlet(0.001), refVerlet(0.001);
    Context mpi(system, verlet, platform);
    platform.recordPairs(mpi, true);
    unique_ptr<Context> reference;
    if (rank == 0)
        reference.reset(new Context(system, refVerlet, Platform::getPlatformByName("Reference")));
    auto set = [&](const vector<Vec3>& x) {
        if (reference)
            reference->setPositions(x);
        mpi.setPositions(rank == 0 ? x : vector<Vec3>());
    };
    auto verify = [&] {
        const int fields = State::Positions | State::Velocities | State::Forces | State::Energy;
        for (int mask : {0, 2, 4, -1}) {
            auto state = mpi.getState(fields, false, mask);
            verifyBonded(platform, mpi, mask);
            if (reference)
                compareState(state, reference->getState(fields, false, mask), 1e-10);
        }
    };
    // Three distinct owners for P >= 3, then move just the center.
    set({{5, 1, 0}, {0.1, 0, 0}, {10, 0, 1}});
    verify();
    set({{5, 1, 0}, {11.9, 0, 0}, {10, 0, 1}});
    verify();
    const auto& stats = platform.getPairDiagnostics(mpi);
    check(stats.builds == 0 && stats.bondBuilds == (size > 1 ? 2 : 1), "Incorrect angle route rebuild");
    // Independently wrapped arms, a half-box tie, then nearly and exactly linear angles.
    set({{11.5, 7, 0}, {0.5, 0, 0}, {6.5, 0, 7}});
    verify();
    set({{1, 0, 0}, {2, 0, 0}, {3, 1e-7, 0}});
    verify();
    set({{1, 0, 0}, {2, 0, 0}, {3, 0, 0}});
    verify();
    direct->setAngleParameters(0, 0, 1, 2, 1.5, 3.0);
    bool rejected = false;
    try {
        direct->updateParametersInContext(mpi);
    }
    catch (const OpenMMException& e) {
        rejected = string(e.what()).find("new Context") != string::npos;
    }
    check(rejected, "In-place angle updates must be rejected");
    verify();
    platform.recordPairs(mpi, false);
    check(stats.evaluatedAngles.empty(), "Disabling tracing retained angle records");
    // One arm has zero length in the minimum image only.
    set({{12, 0, 0}, {0, 0, 0}, {10, 1, 0}});
    for (int field : {State::Forces, State::Energy}) {
        int failed = 0;
        try {
            mpi.getState(field, false, 2);
        }
        catch (const OpenMMException& e) {
            failed = string(e.what()).find("Nonfinite") != string::npos;
        }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        check(failed == size, "Expected collective rejection of zero-length angle arm");
    }
}

void testAnglePreflight(MpiCpuPlatform& platform, int rank, int size) {
    auto reject = [&](auto change, const string& reason) {
        System system;
        for (int i = 0; i < 3; i++)
            system.addParticle(1);
        auto* force = new HarmonicAngleForce();
        system.addForce(force);
        force->addAngle(0, 1, 2, 1, 2);
        if (rank == size-1)
            change(*force);
        VerletIntegrator verlet(0.001);
        int failed = 0;
        try {
            Context context(system, verlet, platform);
        }
        catch (const OpenMMException& e) {
            failed = string(e.what()).find(reason) != string::npos;
        }
        MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        check(failed == size, "Expected collective angle preflight rejection: "+reason);
    };
    reject([](auto& f) { f.setAngleParameters(0, 0, 1, 3, 1, 2); }, "particle index");
    reject([](auto& f) { f.setAngleParameters(0, 0, 1, 2, -0.1, 2); }, "parameters");
    reject([](auto& f) { f.setAngleParameters(0, 0, 1, 2, 3.2, 2); }, "parameters");
    reject([](auto& f) { f.setAngleParameters(0, 0, 1, 2, 1, numeric_limits<double>::quiet_NaN()); }, "parameters");
    if (size > 1) {
        reject([](auto& f) { f.setAngleParameters(0, 2, 1, 0, 1, 2); }, "differ");
        reject([](auto& f) { f.setAngleParameters(0, 0, 1, 2, 1.1, 2); }, "differ");
        reject([](auto& f) { f.setAngleParameters(0, 0, 1, 2, 1, 3); }, "differ");
        reject([](auto& f) { f.setUsesPeriodicBoundaryConditions(true); }, "differ");
        reject([](auto& f) { f.setForceGroup(3); }, "differ");
        reject([](auto& f) { f.addAngle(1, 2, 0, 1, 2); }, "differ");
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
    testBondedBalance(platform, rank, size);
    testBondPreflight(platform, rank, size);
    testAnglePreflight(platform, rank, size);
    testAngles(platform, rank, size);
    testRemoteMigration(platform, rank, size);
    testMotion(platform, rank, size, false);
    testMotion(platform, rank, size, true);
}
