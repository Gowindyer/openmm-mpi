#include "MpiTestUtils.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/PeriodicTorsionForce.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

namespace {
using Key = array<int, 3>;
const int fields = State::Positions | State::Velocities | State::Forces | State::Energy;

void check(bool condition, const string& message) {
    if (!condition)
        throw runtime_error(message);
}

void near(double actual, double expected, double tol, const string& field) {
    check(abs(actual-expected) <= tol*max(1.0, abs(expected)),
          field+" mismatch: "+to_string(actual)+" vs "+to_string(expected));
}

void makeBox(System& system, int count) {
    system.setDefaultPeriodicBoxVectors(Vec3(6, 0, 0), Vec3(0, 5, 0), Vec3(0, 0, 4));
    for (int i = 0; i < count; i++)
        system.addParticle(1.5+i%5);
}

CustomNonbondedForce& addTerm(System& system, double cutoff, int group, bool lj = false) {
    auto* force = new CustomNonbondedForce(lj ?
            "4*strength*w1*w2*(s^12-s^6); s=0.38/r" : "strength*w1*w2*(r-0.7)^2");
    system.addForce(force);
    force->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    force->setCutoffDistance(cutoff);
    force->setForceGroup(group);
    force->addGlobalParameter("strength", 0.7);
    force->addPerParticleParameter("w");
    for (int i = 0; i < system.getNumParticles(); i++)
        force->addParticle({0.5+0.125*(i%7)});
    return *force;
}

// Exhaustive oracle over global IDs.  Use remainder independently of the
// plugin's wrapped grid and pair ownership implementation.
vector<Key> bruteForce(const System& system, const vector<Vec3>& positions, int groups) {
    Vec3 box[3];
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    vector<Key> expected;
    for (int f = 0; f < system.getNumForces(); f++) {
        if (!dynamic_cast<const CustomNonbondedForce*>(&system.getForce(f)))
            continue;
        const auto& force = static_cast<const CustomNonbondedForce&>(system.getForce(f));
        if (!(groups & (1<<force.getForceGroup())))
            continue;
        set<pair<int, int>> excluded;
        for (int k = 0; k < force.getNumExclusions(); k++) {
            int a, b;
            force.getExclusionParticles(k, a, b);
            excluded.insert(minmax(a, b));
        }
        for (int i = 0; i < system.getNumParticles(); i++)
            for (int j = i+1; j < system.getNumParticles(); j++) {
                Vec3 d = positions[j]-positions[i];
                for (int k = 0; k < 3; k++)
                    d[k] = remainder(d[k], box[k][k]);
                if (sqrt(d.dot(d)) < force.getCutoffDistance() && !excluded.count({i, j}))
                    expected.push_back({f, i, j});
            }
    }
    return expected;
}
}

void verifyPairs(MpiCpuPlatform& platform, const Context& context, const State& state, int rank, int size, int groups) {
    const auto& stats = platform.getPairDiagnostics(context);
    const auto& local = stats.evaluated;
    check(accumulate(stats.workerPairs.begin(), stats.workerPairs.end(), size_t(0)) == local.size(),
          "Worker counts disagree with the local pair trace");
    auto ids = platform.getOwnedIds(context);
    set<int> owned(ids.begin(), ids.end());
    vector<int> packed;
    int valid = 1;
    for (auto key : local) {
        if (!owned.count(key[1]) || key[1] >= key[2])
            valid = 0;
        packed.insert(packed.end(), key.begin(), key.end());
    }
    int n = packed.size();
    vector<int> counts(size), offsets(size);
    MPI_Gather(&n, 1, MPI_INT, counts.data(), 1, MPI_INT, 0, MPI_COMM_WORLD);
    exclusive_scan(counts.begin(), counts.end(), offsets.begin(), 0);
    vector<int> all(offsets.back()+counts.back());
    MPI_Gatherv(packed.data(), n, MPI_INT, all.data(), counts.data(), offsets.data(), MPI_INT, 0, MPI_COMM_WORLD);
    if (rank == 0) {
        vector<Key> result;
        for (size_t i = 0; i < all.size(); i += 3)
            result.push_back({all[i], all[i+1], all[i+2]});
        sort(result.begin(), result.end());
        auto expected = bruteForce(context.getSystem(), state.getPositions(), groups);
        if (result != expected) {
            cerr << "Pair multiset differs from brute force (actual " << result.size()
                 << ", expected " << expected.size() << ")" << endl;
            valid = 0;
        }
    }
    MPI_Allreduce(MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    check(valid, "Incorrect pair ownership, ordering or coverage");
}

void compareState(const State& actual, const State& ref, double tol) {
    check(actual.getStepCount() == ref.getStepCount(), "Incorrect step count");
    near(actual.getTime(), ref.getTime(), tol, "time");
    near(actual.getPotentialEnergy(), ref.getPotentialEnergy(), tol, "potential");
    near(actual.getKineticEnergy(), ref.getKineticEnergy(), tol, "kinetic");
    Vec3 net;
    for (size_t i = 0; i < ref.getPositions().size(); i++) {
        net += actual.getForces().at(i);
        for (int j = 0; j < 3; j++) {
            near(actual.getPositions().at(i)[j], ref.getPositions()[i][j], tol, "position");
            near(actual.getVelocities().at(i)[j], ref.getVelocities()[i][j], tol, "velocity");
            near(actual.getForces().at(i)[j], ref.getForces()[i][j], tol, "force");
        }
    }
    check(sqrt(net.dot(net)) < 1e-10, "Nonzero net force after reverse exchange");
}

namespace {
// Equal particle counts conceal the 496 short-range pairs in slab zero.
void testUnequalWork(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 32*size);
    addTerm(system, 0.4, 1).addExclusion(0, 1);
    vector<Vec3> pos;
    if (rank == 0) {
        for (int i = 0; i < 32; i++)
            pos.emplace_back(0.12+0.01*i, 1, 1);
        for (int r = 1; r < size; r++)
            for (int i = 0; i < 32; i++)
                pos.emplace_back((r+0.5)*6/size, 0.6*(i%8), 0.7*(i/8));
    }
    for (string mode : {"Particles", "PairWork"}) {
        VerletIntegrator integrator(0.0001);
        Context mpi(system, integrator, platform, {{"NonbondedKernel", kernel}, {"LoadBalance", mode},
                                                  {"BalanceInterval", "2"}});
        mpi.setPositions(pos);
        platform.recordPairs(mpi, true);
        integrator.step(1);
        // A masked energy query must neither consume nor contaminate a sample.
        mpi.getState(State::Energy, false, 0);
        mpi.getState(State::Energy);
        const auto& d = platform.getPairDiagnostics(mpi);
        check(d.balanceChecks == 0, "getState advanced balance interval");
        integrator.step(1);
        auto state = mpi.getState(fields);
        verifyPairs(platform, mpi, state, rank, size, -1);
        if (size == 1) {
            check(d.balanceChecks == 0 && d.cuts.empty(), "Single rank should skip balancing");
            continue;
        }
        check(d.balanceChecks == 1, "Unexpected balance cadence");
        if (mode == "Particles") {
            check(d.rebalances == 0 && d.imbalanceBefore == 1, "Uniform particle counts triggered migration");
            continue;
        }
        check(d.rebalances == 1, "Hidden pair imbalance was not corrected");
        int peak = int(platform.getOwnedIds(mpi).size()+d.evaluated.size());
        MPI_Allreduce(MPI_IN_PLACE, &peak, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
        near(d.imbalanceBefore, (32+495)*double(size)/(32*size+495), 1e-12, "initial pair weight");
        near(d.imbalanceAfter, peak*double(size)/(32*size+495), 1e-12, "predicted pair weight");
        check(d.imbalanceAfter <= 0.9*d.imbalanceBefore, "Cut did not reduce actual peak work");
        if (rank == 0)
            cout << "Equal counts ranks=" << size << " kernel=" << kernel << " peak/mean "
                 << d.imbalanceBefore << " -> " << d.imbalanceAfter << endl;
    }
}

// Identical loads on six compact groups. The middle two are close in x
// but disjoint in y. The count median splits their halos unnecessarily.
void testCostCuts(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    if (size != 2)
        return;
    System system;
    makeBox(system, 48);
    addTerm(system, 0.2, 1);
    vector<Vec3> pos;
    if (rank == 0) {
        double x[] = {0.35, 0.68, 1.4, 1.48, 2.2, 2.6};
        for (int i = 0; i < 48; i++)
            pos.emplace_back(x[i/8], 0.5*(i/8)+0.013*(i%8), 1);
    }
    VerletIntegrator serial(0.0001);
    unique_ptr<Context> reference;
    if (!rank) {
        reference = make_unique<Context>(system, serial, Platform::getPlatformByName("Reference"));
        reference->setPositions(pos);
        serial.step(33);
    }
    for (string mode : {"PairWork", "CommunicationAware"}) {
        VerletIntegrator verlet(0.0001);
        Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}, {"LoadBalance", mode},
                                              {"BalanceInterval", "32"}});
        mpi.setPositions(pos);
        platform.recordPairs(mpi, true);
        platform.startProfiling(mpi);
        verlet.step(33);
        auto profile = platform.stopProfiling(mpi);
        State state = mpi.getState(fields);
        verifyPairs(platform, mpi, state, rank, size, -1);
        if (!rank)
            compareState(state, reference->getState(fields), kernel == "Scalar" ? 1e-9 : 1e-4);
        const auto& d = platform.getPairDiagnostics(mpi);
        bool aware = mode == "CommunicationAware";
        check(d.balanceChecks == 1 && d.rebalances == 1 && d.builds == 2, "Expected a single cut change");
        check(d.ghosts == (aware ? 0 : 8), "Unexpected snapshot size after boundary refinement");
        check(profile.balanceInputBytes == (aware ? 769 : 256)*sizeof(unsigned long long),
              "Unexpected histogram size");
        near(d.imbalanceAfter, aware ? 4.0/3 : 1.0, 1e-12, "post-cut weight");
    }
}

// Isolate migration with a force-free system. Changing ownership for just
// one step costs more than it saves, whereas a longer interval pays off.
void testMoveCost(MpiCpuPlatform& platform, int rank, int size) {
    System system;
    makeBox(system, 4*size);
    vector<Vec3> pos;
    if (rank == 0)
        for (int i = 0; i < 4*size; i++)
            pos.emplace_back(6.0*(i/4+0.5)/(size*size), i%4, 0);
    for (int interval : {1, 128}) {
        VerletIntegrator verlet(0.001);
        Context mpi(system, verlet, platform, {{"LoadBalance", "CommunicationAware"},
                                              {"BalanceInterval", to_string(interval)}});
        mpi.setPositions(pos);
        auto start = platform.getPairDiagnostics(mpi).cuts;
        verlet.step(interval);
        const auto& d = platform.getPairDiagnostics(mpi);
        bool accepted = size > 1 && interval > 1;
        check(d.balanceChecks == (size > 1) && d.rebalances == accepted && (d.cuts != start) == accepted,
              "Incorrect migration cost guard");
        int expected = accepted ? 4 : (rank == 0 ? 4*size : 0);
        check(int(platform.getOwnedIds(mpi).size()) == expected, "Incorrect ownership after migration decision");
        mpi.setPositions(pos);
        check(d.cuts == start, "Failed to reset cost-aware cuts");
    }
}

// Hold post-step positions fixed while varying the projected crossings.
// With drift, every possible split of the four groups is about to be
// crossed. Neither existing slab boundary is in their path.
void testCrossingCost(MpiCpuPlatform& platform, int rank, int size) {
    if (size != 2)
        return;
    System system;
    makeBox(system, 16);
    for (double velocity : {0.0, 8.0, -8.0}) {
        vector<Vec3> pos, vel;
        if (!rank)
            for (int i = 0; i < 16; i++) {
                pos.emplace_back(0.75+0.4*(i/4)-0.064*velocity, i%4, 0);
                vel.emplace_back(velocity, 0, 0);
            }
        VerletIntegrator verlet(0.001);
        Context mpi(system, verlet, platform, {{"LoadBalance", "CommunicationAware"}, {"BalanceInterval", "64"}});
        mpi.setPositions(pos);
        mpi.setVelocities(vel);
        verlet.step(64);
        const auto& d = platform.getPairDiagnostics(mpi);
        check(d.imbalanceBefore == 2 && d.rebalances == (velocity == 0), "Wrong projected crossing decision");
    }
}

// Same positions and no evaluated pairs. Including a list with many
// excluded candidates should make a short-lived repartition unattractive.
void testRebuildCost(MpiCpuPlatform& platform, int rank, int size) {
    if (size != 2)
        return;
    System system;
    makeBox(system, 256);
    auto& term = addTerm(system, 0.2, 1);
    vector<Vec3> pos;
    for (int i = 0; i < 256; i++) {
        if (!rank)
            pos.emplace_back(i < 128 ? 0.7 : 2.1, 0.001*(i%128), 0);
        for (int j = i/128*128; j < i; j++)
            term.addExclusion(j, i);
    }
    for (int mask : {0, 2}) {
        VerletIntegrator verlet(0.001);
        verlet.setIntegrationForceGroups(mask);
        Context mpi(system, verlet, platform, {{"LoadBalance", "CommunicationAware"}, {"BalanceInterval", "32"}});
        mpi.setPositions(pos);
        verlet.step(32);
        const auto& d = platform.getPairDiagnostics(mpi);
        check(d.imbalanceBefore == 2 && d.rebalances == (mask == 0), "Rebuild cost ignored or stale");
    }
}

// Translate a narrow cluster through the periodic seam and across the new
// boundaries. Compare every step against an independent serial trajectory.
void testMovingCuts(MpiCpuPlatform& platform, int rank, int size, const string& kernel, const string& mode) {
    System system;
    makeBox(system, 96);
    addTerm(system, 1.23, 1).addExclusion(0, 95);
    addTerm(system, 0.73, 2).addExclusion(5, 7);
    auto* bonds = new HarmonicBondForce();
    system.addForce(bonds);
    bonds->setUsesPeriodicBoundaryConditions(true);
    bonds->addBond(95, 1, 1.1, 2);
    auto* angles = new HarmonicAngleForce();
    system.addForce(angles);
    angles->setUsesPeriodicBoundaryConditions(true);
    angles->addAngle(1, 77, 20, 1.1, 0.7);
    vector<Vec3> pos, vel;
    VerletIntegrator serial(0.001), verlet(0.001);
    unique_ptr<Context> reference;
    if (rank == 0) {
        for (int i = 0; i < 96; i++) {
            pos.emplace_back(-0.047+0.009*i, 0.21*(i%9), 0.27*(i%7));
            vel.emplace_back(72, 0, 0);
        }
        reference = make_unique<Context>(system, serial, Platform::getPlatformByName("Reference"));
        reference->setPositions(pos);
        reference->setVelocities(vel);
    }
    Context mpi(system, verlet, platform, {{"LoadBalance", mode}, {"BalanceInterval", "2"},
                                          {"NonbondedKernel", kernel}});
    check(platform.getPropertyValue(mpi, "LoadBalance") == mode &&
          platform.getPropertyValue(mpi, "BalanceInterval") == "2", "Wrong load balance properties");
    mpi.setPositions(pos);
    mpi.setVelocities(vel);
    platform.recordPairs(mpi, true);
    const auto& d = platform.getPairDiagnostics(mpi);
    auto original = d.cuts;
    for (int step = 0; step <= 8; step++) {
        if (step) {
            verlet.step(1);
            if (rank == 0)
                serial.step(1);
        }
        for (int mask : {-1, 2}) {
            State state = mpi.getState(fields, false, mask);
            verifyPairs(platform, mpi, state, rank, size, mask);
            verifyBonded(platform, mpi, mask);
            if (rank == 0)
                compareState(state, reference->getState(fields, false, mask), kernel == "Scalar" ? 1e-9 : 1e-4);
        }
        if (size > 1) {
            check(d.balanceChecks == step/2 && int(d.cuts.size()) == size+1 &&
                  adjacent_find(d.cuts.begin(), d.cuts.end(), greater_equal<int>()) == d.cuts.end(),
                  "Invalid cuts or balance cadence");
        }
    }
    if (size > 1 && mode == "PairWork")
        check(d.rebalances >= 2 && d.repairs > 0, "Moving cluster did not exercise repeated cuts and repair");
    verlet.step(1);
    mpi.setPositions(pos);
    check(d.cuts == original, "setPositions did not reset cuts");
    int checks = d.balanceChecks;
    verlet.step(1);
    check(d.balanceChecks == checks, "setPositions did not reset cadence");
    auto state = mpi.getState(fields);
    verifyPairs(platform, mpi, state, rank, size, -1);
    verifyBonded(platform, mpi, -1);
}

void testCells(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 256);
    auto& first = addTerm(system, 1.9, 1);
    first.addExclusion(1, 0);
    auto& second = addTerm(system, 1.0, 2);
    second.addExclusion(3, 2);
    vector<Vec3> pos;
    VerletIntegrator referenceIntegrator(0.001);
    unique_ptr<Context> reference;
    if (rank == 0) {
        // Periodic corner, rank boundary, just inside/outside and exactly at
        // cutoff, and a pair separated by an entire intervening thin slab.
        pos = {{0.1, 0.1, 0.1}, {5.9, 4.9, 3.9}, {2.9, 1, 1}, {3, 1, 1},
               {0, 2, 2}, {1, 2, 2}, {0.99999, 2, 2}, {1.00001, 2, 2},
               {1.45, 3, 2}, {3.05, 3, 2}, {-6.25, 0, 0}, {12.2, 0, 0}};
        mt19937 rng(913);
        uniform_real_distribution<double> rand01(0, 1);
        while (pos.size() < 256)
            pos.emplace_back(6*rand01(rng), 5*rand01(rng), 4*rand01(rng));
        reference.reset(new Context(system, referenceIntegrator, Platform::getPlatformByName("Reference")));
        reference->setPositions(pos);
    }
    for (string scale : {"0.5", "1", "2"}) {
        VerletIntegrator verlet(0.001);
        Context mpi(system, verlet, platform, {{"CellScale", scale}, {"NonbondedKernel", kernel}});
        check(platform.getPropertyValue(mpi, "NonbondedKernel") == kernel, "Wrong kernel property");
        int threads = stoi(platform.getPropertyDefaultValue("Threads"));
        check(stoi(platform.getPropertyValue(mpi, "Threads")) == threads, "Wrong Threads property");
        mpi.setPositions(pos);
        platform.recordPairs(mpi, true);
        for (int mask : {-1, 2, 4, 0}) {
            State state = mpi.getState(fields, false, mask);
            verifyPairs(platform, mpi, state, rank, size, mask);
            if (rank == 0)
                compareState(state, reference->getState(fields, false, mask), kernel == "Scalar" ? 1e-10 : 5e-5);
            else
                check(state.getForces().empty(), "Non-root global force buffer");
            const auto& stats = platform.getPairDiagnostics(mpi);
            check(stats.builds == 1, "Rebuilt unchanged Verlet list");
            if (mask == -1) {
                check(stats.workerPairs.size() == size_t(threads) &&
                      *min_element(stats.workerPairs.begin(), stats.workerPairs.end()) > 0,
                      "Expected work on every thread in the dense cell test");
                int ghosts = stats.ghosts, work = stats.evaluated.size(), maxWork = 0, total = 0;
                MPI_Reduce(&work, &maxWork, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
                MPI_Reduce(&work, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                int allGhosts = 0;
                MPI_Reduce(&ghosts, &allGhosts, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
                if (rank == 0)
                    cout << "N=256 ranks=" << size << " cellScale=" << scale << " pairs=" << total
                         << " ghosts/owned=" << allGhosts/256.0 << " max/mean pair work=" << maxWork*double(size)/total << endl;
            }
        }
    }
}

void testOverlap(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    // Local clusters straddle the seam. Other ranks are empty. Move a
    // particle on every step so a stale receive buffer changes the force.
    System system;
    makeBox(system, 62);
    addTerm(system, 0.65, 1).addExclusion(4, 5);
    addTerm(system, 0.48, 2).addExclusion(0, 61);
    VerletIntegrator a(0.002), b(0.002);
    a.setIntegrationForceGroups(0);
    b.setIntegrationForceGroups(0);
    Context blocking(system, a, platform, {{"NonbondedKernel", kernel}, {"OverlapHalo", "false"}});
    Context concurrent(system, b, platform, {{"NonbondedKernel", kernel}, {"OverlapHalo", "true"}});
    check(platform.getPropertyValue(blocking, "OverlapHalo") == "false" &&
          platform.getPropertyValue(concurrent, "OverlapHalo") == "true", "OverlapHalo property mismatch");
    vector<Vec3> x, v;
    if (rank == 0) {
        for (int i = 0; i < 62; i++)
            x.emplace_back((i%2 ? -1 : 1)*(0.11+0.012*(i%7)), 0.08*(i/14), 0.035*(i%11));
        x[61][0] = -0.005;
        v.resize(x.size());
        v[61][0] = 1.1;
    }
    for (Context* c : {&blocking, &concurrent}) {
        c->setPositions(x);
        c->setVelocities(v);
        platform.recordPairs(*c, true);
    }
    int step = 0;
    for (int mask : {-1, 2, 0, 4, -1, 2, -1}) {
        if (step) {
            a.step(1);
            b.step(1);
        }
        blocking.setParameter("strength", 0.5+0.1*step);
        concurrent.setParameter("strength", 0.5+0.1*step);
        platform.startProfiling(blocking);
        auto expected = blocking.getState(fields, false, mask);
        auto before = platform.stopProfiling(blocking);
        platform.startProfiling(concurrent);
        auto state = concurrent.getState(fields, false, mask);
        auto after = platform.stopProfiling(concurrent);
        verifyPairs(platform, concurrent, state, rank, size, mask);
        if (!rank)
            compareState(state, expected, kernel == "Scalar" ? 1e-10 : 5e-5);
        bool active = step && mask && size > 1 && (rank == 0 || rank == size-1);
        check(!before.overlapSteps && !before.earlyCandidates && !before.earlyPairs,
              "Blocking mode scheduled early work");
        check(after.haloRefreshes == size_t(active) && after.overlapSteps == size_t(active) &&
              (after.earlyPairs > 0) == active && after.earlyPairs <= after.earlyCandidates &&
              after.earlyPairs <= after.pairs, "Incorrect overlap scheduling or force mask");
        check(before.pairs == after.pairs && before.ghostVectors == after.ghostVectors &&
              before.reverseVectors == after.reverseVectors && before.haloMessages == after.haloMessages &&
              before.calls == after.calls, "Overlap changed the exchange or pair count");
        if (step == 3 && size > 1)
            check(platform.getPairDiagnostics(concurrent).repairs == 1, "Missing overlap route repair");
        step++;
    }
}

void testThreadBuffers(MpiCpuPlatform& platform, int rank, const string& kernel) {
    // Compare two simultaneous contexts on the same rank. Both terms
    // write to shared endpoints and have different exclusions and cutoffs.
    System system;
    makeBox(system, 96);
    addTerm(system, 1.6, 1).addExclusion(0, 1);
    addTerm(system, 1.1, 2).addExclusion(1, 2);
    VerletIntegrator one(0.001), two(0.001);
    Context serial(system, one, platform, {{"Threads", "1"}, {"NonbondedKernel", kernel}});
    Context parallel(system, two, platform, {{"Threads", "2"}, {"NonbondedKernel", kernel}});
    check(platform.getPropertyValue(serial, "Threads") == "1" &&
          platform.getPropertyValue(parallel, "Threads") == "2", "Context thread counts must be independent");
    vector<Vec3> x;
    if (rank == 0)
        for (int i = 0; i < 96; i++)
            x.emplace_back(0.1*(i%8)-0.33, 0.15*((i/8)%4), 0.17*(i/32));
    serial.setPositions(x);
    parallel.setPositions(x);
    // Verlet can request forces even when reporting just the energy.
    // Mask out both terms to verify that the pool remains idle.
    platform.startProfiling(parallel);
    parallel.getState(State::Energy, false, 0);
    check(platform.stopProfiling(parallel).peakWorkerForceBytes == 0, "Disabled group used thread buffers");
    for (int mask : {-1, 4, 2, 0, -1}) {
        serial.setParameter("strength", 1.0+0.1*mask);
        parallel.setParameter("strength", 1.0+0.1*mask);
        auto ref = serial.getState(fields, false, mask);
        platform.startProfiling(parallel);
        auto state = parallel.getState(fields, false, mask);
        auto profile = platform.stopProfiling(parallel);
        check(profile.workerPairs.size() == 2 && profile.pairs == profile.workerPairs[0]+profile.workerPairs[1],
              "Incorrect thread accounting across terms");
        if (rank == 0) {
            compareState(state, ref, kernel == "Scalar" ? 1e-10 : 5e-5);
            if (mask != 0)
                check(profile.workerPairs[0] && profile.workerPairs[1] && profile.peakWorkerForceBytes > 0,
                      "Missing worker contributions");
        }
    }
}

void testLennardJones(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 8);
    auto& force = addTerm(system, 1.25, 0, true);
    force.addExclusion(5, 4);
    VerletIntegrator verlet(0.002), cpuVerlet(0.002), refVerlet(0.002);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    unique_ptr<Context> cpu, reference;
    vector<Vec3> pos, vel;
    if (rank == 0) {
        // IDs 0 and 1 interact across the periodic seam. The reverse force
        // reaches ID 1 before it migrates through x=6. IDs 2 and 3 straddle x=3.
        pos = {{0.46, 0.5, 0.5}, {5.998, 0.5, 0.5}, {3.32, 2, 2}, {2.87, 2, 2},
               {0.01, 4, 3}, {5.99, 4, 3}, {1.95, 3.5, 1}, {3.21, 3.5, 1}};
        vel.resize(pos.size());
        vel[1] = Vec3(1.5, 0, 0);
        vel[6] = Vec3(1.0, 0, 0);
        cpu.reset(new Context(system, cpuVerlet, Platform::getPlatformByName("CPU"), {{"Threads", "1"}}));
        reference.reset(new Context(system, refVerlet, Platform::getPlatformByName("Reference")));
        for (Context* c : {cpu.get(), reference.get()}) {
            c->setPositions(pos);
            c->setVelocities(vel);
        }
    }
    mpi.setPositions(pos);
    mpi.setVelocities(vel);
    for (int step = 0; step <= 12; step++) {
        if (step == 4) {
            mpi.setParameter("strength", 0.42);
            if (rank == 0) {
                cpu->setParameter("strength", 0.42);
                reference->setParameter("strength", 0.42);
            }
        }
        auto actual = mpi.getState(fields);
        verifyPairs(platform, mpi, actual, rank, size, -1);
        if (rank == 0) {
            compareState(actual, reference->getState(fields), kernel == "Scalar" ? 1e-10 : 5e-5);
            compareState(actual, cpu->getState(fields), 5e-5);
            if (step == 1)
                check(actual.getPositions()[1][0] > 6, "Expected a crossing after reverse exchange");
        }
        if (size > 1 && step == 1) {
            const auto& stats = platform.getPairDiagnostics(mpi);
            check(stats.builds == 1 && stats.repairs == 1, "Short crossing triggered a full search");
        }
        if (step < 12) {
            verlet.step(1);
            if (rank == 0) {
                refVerlet.step(1);
                cpuVerlet.step(1);
            }
        }
    }
    if (size > 1) {
        if (rank == size-1)
            mpi.setParameter("strength", 0.2);
        bool failed = false;
        try {
            mpi.getState(State::Forces);
        }
        catch (const OpenMMException& e) {
            failed = string(e.what()).find("global parameters") != string::npos;
        }
        check(failed, "Accepted mismatched global parameters");
    }
}

void testSkin(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 2);
    addTerm(system, 1, 0);
    VerletIntegrator verlet(0.01);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    vector<Vec3> pos, vel;
    if (rank == 0) {
        pos = {{0.52, 0, 0}, {5.47, 0, 0}};
        vel = {{-1, 0, 0}, {1, 0, 0}};
    }
    mpi.setPositions(pos);
    mpi.setVelocities(vel);
    for (int step = 0; step <= 12; step++) {
        const auto state = mpi.getState(fields);
        verifyPairs(platform, mpi, state, rank, size, -1);
        const auto& stats = platform.getPairDiagnostics(mpi);
        if (step == 0 && rank == 0)
            check(stats.candidates == 1 && stats.evaluated.empty(), "Incorrect initial skin pair");
        if (step == 4 && rank == 0)
            check(stats.builds == 1 && stats.evaluated.size() == 1, "Stale halo or missing buffered pair");
        if (step == 12)
            check(stats.builds == 2, "Half-skin motion did not trigger collective rebuild");
        if (step < 12)
            verlet.step(1);
    }
    if (rank == 0)
        pos = {{0.2, 0, 0}, {0.6, 0, 0}};
    mpi.setPositions(pos);
    auto state = mpi.getState(fields);
    verifyPairs(platform, mpi, state, rank, size, -1);
    check(platform.getPairDiagnostics(mpi).builds == 3, "setPositions did not invalidate list");
    if (rank == 0)
        pos[1] = pos[0];
    mpi.setPositions(pos);
    bool failed = false;
    try {
        verlet.step(1);
    }
    catch (const OpenMMException& error) {
        failed = string(error.what()).find("Nonfinite MpiCpu forces") != string::npos;
    }
    check(failed && mpi.getStepCount() == 12, "Singular pair failed to stop all ranks before integration");
    if (rank == 0)
        pos[1][0] = 0.6;
    mpi.setPositions(pos);
    verifyPairs(platform, mpi, mpi.getState(fields), rank, size, -1);
}

void testMigrationRepair(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 10);
    auto& first = addTerm(system, 1.1, 1);
    auto& second = addTerm(system, 0.9, 2);
    first.addExclusion(0, 1);
    first.addExclusion(2, 3);
    first.addExclusion(5, 6);
    second.addExclusion(2, 0);
    second.addExclusion(4, 3);
    // Exact ballistic motion between requests lets us schedule crossings
    // while still checking all forces and energies against Reference.
    VerletIntegrator verlet(0.01), refVerlet(0.01);
    verlet.setIntegrationForceGroups(0);
    refVerlet.setIntegrationForceGroups(0);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    unique_ptr<Context> reference;
    vector<Vec3> x, v;
    if (rank == 0) {
        // IDs 0, 3, 4 cross on steps 1, 3, 6. Pair (0,8) enters the
        // cutoff after migration. Pair (0,9) stays in the original skin
        // although its new distance exceeds the buffered cutoff.
        x = {{5.994, 0, 0}, {0.32, 0.2, 0}, {5.64, 0.03, 0}, {0.025, 0.4, 0}, {0.055, 0.8, 0},
             {5.5, 0.88, 0}, {5.14, 0.15, 0}, {0.75, 0, 0}, {1.12, 0, 0}, {4.678, 0, 0}};
        v.resize(x.size());
        v[0][0] = 1;
        v[3][0] = v[4][0] = -1;
        reference.reset(new Context(system, refVerlet, Platform::getPlatformByName("Reference")));
        reference->setPositions(x);
        reference->setVelocities(v);
    }
    mpi.setPositions(x);
    mpi.setVelocities(v);
    const auto& stats = platform.getPairDiagnostics(mpi);
    auto verify = [&](int mask) {
        auto state = mpi.getState(fields, false, mask);
        verifyPairs(platform, mpi, state, rank, size, mask);
        if (rank == 0)
            compareState(state, reference->getState(fields, false, mask), kernel == "Scalar" ? 1e-10 : 5e-5);
    };
    auto advance = [&](int steps) {
        verlet.step(steps);
        if (reference)
            refVerlet.step(steps);
    };
    auto total = [](size_t local) {
        int value = local;
        MPI_Allreduce(MPI_IN_PLACE, &value, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
        return value;
    };
    verify(-1);
    int initial = total(stats.candidates);
    for (int step = 1; step <= 10; step++) {
        advance(1);
        // Group 2 misses two repairs. Its old exclusion indices are stale.
        platform.startProfiling(mpi);
        verify(step <= 3 ? 2 : -1);
        auto profile = platform.stopProfiling(mpi);
        bool promoted = size > 1 && (step == 1 || step == 3 || step == 6);
        int notices = total(profile.haloIds);
        check(promoted ? notices > 0 && notices < 10 : notices == 0, "Expected only promoted halo IDs");
        check(!profile.referenceVectors && !profile.snapshotExtraVectors, "Repair resent snapshot coordinates");
        check(profile.reverseVectors == size_t(stats.activeGhosts), "Inactive ghost returned a force");
        int crossings = size == 1 ? 0 : 1+(step >= 3)+(step >= 6);
        check(stats.builds == 1 && stats.repairs == crossings, "Wrong migration action");
        check(total(stats.searchedRows) == 10+crossings, "Unexpected number of anchor searches");
        check(total(stats.candidates) == initial, "Repair changed the buffered pair count");
    }
    advance(2);
    verify(-1);
    check(stats.builds == 2, "Migration reset the cumulative displacement");
    // A large jump through multiple slabs invalidates the old snapshot.
    if (reference) {
        v[0][0] = 320;
        reference->setVelocities(v);
    }
    mpi.setVelocities(v);
    advance(1);
    verify(-1);
    check(stats.builds == 3, "Large jump must force a global rebuild");
}

void testRemoteMigration(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    if (size < 3)
        return;
    // The owner of ID 0 never moves and never receives a particle.
    // Its partner changes owners twice, leaving an empty slab each time.
    System system;
    makeBox(system, 2);
    system.setDefaultPeriodicBoxVectors(Vec3(6, 0, 0), Vec3(0, 6, 0), Vec3(0, 0, 6));
    addTerm(system, 2.7, 0);
    VerletIntegrator verlet(0.01);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    const double width = 6.0/size;
    vector<Vec3> positions;
    if (rank == 0)
        positions = {{width-0.1, 0, 0}, {2*width-0.005, 0, 0}};
    mpi.setPositions(positions);
    for (int step = 0; step <= 2; step++) {
        if (step) {
            vector<Vec3> speeds;
            if (rank == 0)
                speeds = {{}, {step == 1 ? 1.0 : -1.0, 0, 0}};
            mpi.setVelocities(speeds);
            verlet.step(1);
        }
        platform.startProfiling(mpi);
        auto state = mpi.getState(fields);
        auto profile = platform.stopProfiling(mpi);
        check(!profile.earlyPairs && !profile.overlapSteps, "A ghost-only pair ran before completion");
        verifyPairs(platform, mpi, state, rank, size, -1);
        const auto& stats = platform.getPairDiagnostics(mpi);
        check(stats.builds == 1 && stats.repairs == step, "Missing remote route repair");
        if (rank == 0) {
            check(stats.searchedRows == 1, "Stationary anchor was searched again");
            double r = state.getPositions()[1][0]-state.getPositions()[0][0];
            double f = 2*0.7*0.5*0.625*(r-0.7);
            double tolerance = kernel == "Scalar" ? 1e-12 : 1e-6;
            near(state.getForces()[0][0], f, tolerance, "stationary anchor force");
            near(state.getForces()[1][0], -f, tolerance, "migrating partner force");
        }
    }
}

void testHaloPromotion(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    if (size < 2)
        return;
    // A and B cross the seam in opposite directions. Their initial partner
    // at -1.23 is in the extra snapshot margin on rank zero, outside R=1.2.
    // The new anchor needs that buffered pair after the crossing. A third
    // particle at 0.985 enters the physical cutoff while the list is reused.
    System system;
    makeBox(system, 5);
    addTerm(system, 1, 1);
    VerletIntegrator verlet(0.01), referenceVerlet(0.01);
    verlet.setIntegrationForceGroups(0);
    referenceVerlet.setIntegrationForceGroups(0);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    unique_ptr<Context> reference;
    vector<Vec3> x, v;
    if (!rank) {
        x = {{-0.05, 0, 0}, {0.04, 0.4, 0}, {-1.23, 0, 0}, {0.985, 0, 0}, {-0.9, 1.8, 0}};
        v = {{2, 0, 0}, {-2, 0, 0}, {}, {}, {}};
        reference.reset(new Context(system, referenceVerlet, Platform::getPlatformByName("Reference")));
        reference->setPositions(x);
        reference->setVelocities(v);
    }
    mpi.setPositions(x);
    mpi.setVelocities(v);
    const auto& d = platform.getPairDiagnostics(mpi);
    for (int step : {0, 1, 2, 4}) {
        if (step) {
            int advance = step == 4 ? 2 : 1;
            verlet.step(advance);
            if (reference)
                referenceVerlet.step(advance);
        }
        platform.startProfiling(mpi);
        auto state = mpi.getState(fields);
        auto p = platform.stopProfiling(mpi);
        verifyPairs(platform, mpi, state, rank, size, -1);
        if (reference)
            compareState(state, reference->getState(fields), kernel == "Scalar" ? 1e-10 : 5e-5);
        check(d.builds == 1 && !p.referenceVectors, "Changed the frozen snapshot");
        unsigned long long totals[] = {d.candidates, size_t(d.ghosts), size_t(d.activeGhosts),
                                       p.ghostVectors, p.reverseVectors, p.snapshotExtraVectors};
        MPI_Allreduce(MPI_IN_PLACE, totals, 6, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
        check(totals[0] == 4 && totals[2] < totals[1], "Incorrect active halo or missing buffered pair");
        check(totals[4] == totals[2] && totals[3] == totals[4]+totals[5], "Snapshot payload mismatch");
        if (step == 4)
            check(d.repairs > 0 && (rank != 0 || d.activeGhosts >= 2), "Promoted anchor lost a remote partner");
    }
}

void testLocalHalo(MpiCpuPlatform& platform, int rank, int size) {
    // A sparse halo in a box much wider than the cutoff. Every particle
    // has six nearest neighbors at r=1 and all further shells are outside.
    constexpr int nx = 64, ny = 32, nz = 32, n = nx*ny*nz;
    System system;
    system.setDefaultPeriodicBoxVectors(Vec3(nx, 0, 0), Vec3(0, ny, 0), Vec3(0, 0, nz));
    auto* term = new CustomNonbondedForce("4*((0.85/r)^12-(0.85/r)^6)");
    term->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    term->setCutoffDistance(1.1);
    system.addForce(term);
    vector<Vec3> positions;
    for (int i = 0; i < n; i++) {
        system.addParticle(1);
        term->addParticle({});
        if (rank == 0)
            positions.emplace_back(i%nx+0.5, (i/nx)%ny+0.5, i/(nx*ny)+0.5);
    }
    double s6 = pow(0.85, 6);
    for (string scale : {"0.5", "1", "2"}) {
        VerletIntegrator verlet(0.001);
        Context mpi(system, verlet, platform, {{"CellScale", scale}});
        mpi.setPositions(positions);
        auto state = mpi.getState(State::Forces | State::Energy);
        const auto& stats = platform.getPairDiagnostics(mpi);
        int expected = 0;
        for (int x = 0; x < nx; x++) {
            double center = (rank+0.5)*nx/size;
            double distance = abs(remainder(x+0.5-center, nx))-0.5*nx/size;
            if (distance > 0 && distance < 1.43)
                expected += ny*nz;
        }
        check(stats.ghosts == expected, "Halo includes interior particles or misses boundary layers");
        check(stats.haloPeers == min(size-1, 2), "Contacted a non-neighbor slab");
        check(stats.activeGhosts == (size == 1 ? 0 : (rank == 0 ? 2 : int(rank < size-1))*ny*nz),
              "Lattice should request only the forward plane and rank zero's periodic plane");
        int localPairs = stats.candidates, total = 0, maxPairs = 0, ghosts = 0;
        MPI_Reduce(&localPairs, &total, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        MPI_Reduce(&localPairs, &maxPairs, 1, MPI_INT, MPI_MAX, 0, MPI_COMM_WORLD);
        MPI_Reduce(&stats.ghosts, &ghosts, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);
        if (rank == 0) {
            check(total == 3*n, "Unexpected lattice pair count");
            near(state.getPotentialEnergy(), 3*n*4*(s6*s6-s6), 2e-11, "lattice energy");
            for (const Vec3& f : state.getForces())
                check(f.dot(f) < 1e-20, "Unbalanced lattice force");
            cout << "N=" << n << " LJ lattice ranks=" << size << " cellScale=" << scale
                 << " pairs=" << total << " ghosts/owned=" << ghosts/double(n)
                 << " max/mean pair work=" << maxPairs*double(size)/total << endl;
        }
    }
}

void testTables(MpiCpuPlatform& platform, int rank, int size, const string& kernel) {
    System system;
    makeBox(system, 6);
    auto& force = addTerm(system, 1.0, 3);
    force.setEnergyFunction("strength*(a(lo,hi)*r^2+b(lo,hi)*r); lo=min(w1,w2); hi=max(w1,w2)");
    // Rounding (0.4, 1.6) selects index 4 in a and index 6 in b.
    auto* a = new Discrete2DFunction(2, 3, {1, 2, 3, 4, 5, 6});
    force.addTabulatedFunction("a", a);
    force.addTabulatedFunction("b", new Discrete2DFunction(3, 3, {1, 2, 3, 4, 5, 6, 7, 8, 9}));
    for (int i = 0; i < 6; i++)
        force.setParticleParameters(i, {i == 1 || i == 2 ? 1.6 : 0.4});
    force.addExclusion(4, 5);
    VerletIntegrator verlet(0.001), refVerlet(0.001);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    vector<Vec3> positions;
    unique_ptr<Context> reference;
    if (rank == 0) {
        // Three pairs across the periodic seam, reversed types on the
        // second pair and a cross-rank exclusion on the third.
        for (double y : {0.0, 1.5, 3.0}) {
            positions.emplace_back(-0.25, y, 0);
            positions.emplace_back(0.25, y, 0);
        }
        reference.reset(new Context(system, refVerlet, Platform::getPlatformByName("Reference")));
        reference->setPositions(positions);
    }
    mpi.setPositions(positions);
    for (double strength : {0.7, 1.25}) {
        mpi.setParameter("strength", strength);
        auto state = mpi.getState(fields, false, 1<<3);
        verifyPairs(platform, mpi, state, rank, size, 1<<3);
        if (rank == 0) {
            reference->setParameter("strength", strength);
            double tol = kernel == "Scalar" ? 1e-12 : 1e-6;
            compareState(state, reference->getState(fields), kernel == "Scalar" ? 1e-10 : tol);
            near(state.getPotentialEnergy(), 2*strength*(5*0.25+7*0.5), tol, "rectangular lookup");
            near(state.getForces()[0][0], 12*strength, tol, "table derivative");
        }
    }
    check(platform.getPairDiagnostics(mpi).builds == 1, "Global parameter update rebuilt the list");
    a->setFunctionParameters(2, 3, {1, 2, 3, 4, 0, 6});
    bool rejected = false;
    try {
        force.updateParametersInContext(mpi);
    }
    catch (const OpenMMException& e) {
        rejected = string(e.what()).find("new Context") != string::npos;
    }
    check(rejected, "Accepted an in-place table update");
    auto oldState = mpi.getState(State::Energy);
    VerletIntegrator newVerlet(0.001);
    Context updated(system, newVerlet, platform, {{"NonbondedKernel", kernel}});
    updated.setPositions(positions);
    auto newState = updated.getState(State::Energy);
    if (rank == 0) {
        near(oldState.getPotentialEnergy(), 2*1.25*(5*0.25+7*0.5), 1e-12, "original table snapshot");
        near(newState.getPotentialEnergy(), 2*0.7*7*0.5, kernel == "Scalar" ? 1e-12 : 1e-6, "updated table snapshot");
    }
}

void testZeroAttraction(MpiCpuPlatform& platform, int rank, int size) {
    // A zero coefficient only disables attraction. The repulsive term
    // still contributes epsilon and a force of magnitude 24*epsilon/sigma.
    System system;
    makeBox(system, 2);
    const double sigma = 0.462215, epsilon = 1.740544;
    auto& force = addTerm(system, 1.0, 0);
    force.setEnergyFunction("step(base-r)*(4*eps*(s^12-s^6)+eps)-eps*attract(w1,w2);"
                            "base=sigma*2^(1/6); s=sigma/r");
    force.addGlobalParameter("eps", epsilon);
    force.addGlobalParameter("sigma", sigma);
    force.addTabulatedFunction("attract", new Discrete2DFunction(2, 2, {1, 1, 1, 0}));
    for (int i = 0; i < 2; i++)
        force.setParticleParameters(i, {1});
    VerletIntegrator verlet(0.001);
    Context mpi(system, verlet, platform);
    check(platform.getPropertyValue(mpi, "NonbondedKernel") == "Scalar", "Default kernel must preserve double precision");
    platform.recordPairs(mpi, true);
    vector<Vec3> positions;
    if (rank == 0)
        positions = {{-0.5*sigma, 0, 0}, {0.5*sigma, 0, 0}};
    mpi.setPositions(positions);
    auto state = mpi.getState(fields);
    verifyPairs(platform, mpi, state, rank, size, -1);
    if (rank == 0) {
        near(state.getPotentialEnergy(), epsilon, 1e-11, "repulsion energy");
        near(state.getForces()[0][0], -24*epsilon/sigma, 1e-11, "repulsion force");
        near(state.getForces()[1][0], 24*epsilon/sigma, 1e-11, "reverse repulsion force");
    }
}

void testVectorCutoff(MpiCpuPlatform& platform, int rank, int size) {
    System system;
    makeBox(system, 4);
    addTerm(system, 1.25, 1);
    auto* term = new CustomNonbondedForce("2*r");
    system.addForce(term);
    term->setForceGroup(2);
    term->setNonbondedMethod(CustomNonbondedForce::CutoffPeriodic);
    term->setCutoffDistance(1);
    term->addExclusion(0, 1);
    for (int i = 0; i < 4; i++)
        term->addParticle({});
    VerletIntegrator verlet(0.001);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", "CpuVector"}});
    platform.recordPairs(mpi, true);
    vector<Vec3> positions;
    // Both distances round to 1 in float. Only the inner pair should
    // contribute, even in a one-lane tail with no particle parameters.
    for (double distance : {1-1e-9, 1.0, 1+1e-9, 1-1e-9}) {
        if (rank == 0)
            positions = {{0, 0, 0}, {distance < 1 ? -0.2 : 2.0, 0, 0}, {0, 2, 0}, {distance, 2, 0}};
        mpi.setPositions(positions);
        // Rebuild the list with changed candidate indices while group 2
        // is inactive. Its exclusion cache must catch up on the next call.
        verifyPairs(platform, mpi, mpi.getState(fields, false, 2), rank, size, 2);
        auto state = mpi.getState(fields, false, 4);
        verifyPairs(platform, mpi, state, rank, size, 4);
        if (rank == 0) {
            near(state.getPotentialEnergy(), distance < 1 ? 2 : 0, 1e-7, "double cutoff");
            near(state.getForces()[2][0], distance < 1 ? 2 : 0, 1e-7, "partial batch force");
        }
    }
    mpi.setParameter("strength", numeric_limits<double>::max());
    bool failed = false;
    try {
        mpi.getState(State::Forces);
    }
    catch (const OpenMMException& e) {
        failed = string(e.what()).find("global parameters") != string::npos;
    }
    check(failed, "Accepted out-of-range vector parameter");
}

void testRejection(MpiCpuPlatform& platform, int rank, int size) {
    auto reject = [&](auto change, const string& expected, const string& kernel = "Scalar") {
        System system;
        makeBox(system, 4);
        auto& term = addTerm(system, 1.1, 0);
        if (rank == size-1)
            change(system, term);
        VerletIntegrator verlet(0.001);
        try {
            Context context(system, verlet, platform, {{"NonbondedKernel", kernel}});
        }
        catch (const OpenMMException& e) {
            check(string(e.what()).find(expected) != string::npos, e.what());
            return;
        }
        throw runtime_error("Expected collective rejection of "+expected);
    };
    reject([](auto& s, auto&) { s.addForce(new PeriodicTorsionForce()); }, "Unsupported Force");
    reject([](auto&, auto& f) { f.setEnergyFunction("r+missing"); }, "Unknown");
    reject([](auto&, auto& f) { f.addInteractionGroup({0}, {1}); }, "interaction groups");
    reject([](auto&, auto& f) { f.setCutoffDistance(2.1); }, "cutoff");
    reject([](auto&, auto& f) { f.addExclusion(1, 2); f.addExclusion(2, 1); }, "duplicate");
    reject([](auto&, auto& f) { f.setParticleParameters(2, {}); }, "parameter count");
    reject([](auto&, auto& f) { f.setParticleParameters(2, {1e50}); }, "CpuVector range", "CpuVector");
    reject([](auto&, auto& f) {
        f.addTabulatedFunction("a", new Discrete2DFunction(1, 1, {1e50}));
    }, "CpuVector range", "CpuVector");
    reject([](auto&, auto& f) { f.addTabulatedFunction("a", new Discrete1DFunction({1, 2})); }, "Discrete2D");
    reject([](auto&, auto& f) { f.addTabulatedFunction("", new Discrete2DFunction(1, 1, {1})); }, "Empty");
    reject([](auto&, auto& f) {
        f.addTabulatedFunction("a", new Discrete2DFunction(1, 1, {1}));
        f.setEnergyFunction("r*a(w1,w2)+missing");
    }, "Unknown");
    reject([](auto&, auto& f) { f.addTabulatedFunction("a", new Discrete2DFunction(0, 2, {})); }, "dimensions");
    reject([](auto&, auto& f) {
        f.addTabulatedFunction("a", new Discrete2DFunction(1, 1, {numeric_limits<double>::infinity()}));
    }, "Nonfinite");
    reject([](auto&, auto& f) {
        f.addTabulatedFunction("a", new Discrete2DFunction(1, 1, {2}));
        f.addTabulatedFunction("a", new Discrete2DFunction(1, 1, {3}));
    }, "duplicate");
    if (size > 1) {
        reject([](auto&, auto& f) { f.setCutoffDistance(1.2); }, "differ");
        reject([](auto&, auto& f) { f.setParticleParameters(3, {0.25}); }, "differ");
        reject([](auto&, auto& f) { f.addExclusion(1, 3); }, "differ");
        // Keep the expression identical so only the table fingerprint
        // can detect a changed name, layout or single element.
        auto rejectTable = [&](const string& name, int nx, int ny, double value) {
            System system;
            makeBox(system, 2);
            auto& force = addTerm(system, 1, 0);
            if (rank == size-1)
                force.addTabulatedFunction(name, new Discrete2DFunction(nx, ny, {1, value}));
            else
                force.addTabulatedFunction("a", new Discrete2DFunction(1, 2, {1, 2}));
            VerletIntegrator verlet(0.001);
            bool failed = false;
            try {
                Context context(system, verlet, platform);
            }
            catch (const OpenMMException& e) {
                failed = string(e.what()).find("differ") != string::npos;
            }
            check(failed, "Accepted inconsistent table definitions");
        };
        rejectTable("b", 1, 2, 2);
        rejectTable("a", 2, 1, 2);
        rejectTable("a", 1, 2, 3);
    }
}
}

void testMpiPairs(MpiCpuPlatform& platform, int rank, int size) {
    testRejection(platform, rank, size);
    testVectorCutoff(platform, rank, size);
    testZeroAttraction(platform, rank, size);
    testMoveCost(platform, rank, size);
    testCrossingCost(platform, rank, size);
    testRebuildCost(platform, rank, size);
    for (string kernel : {"Scalar", "CpuVector"}) {
        testTables(platform, rank, size, kernel);
        testUnequalWork(platform, rank, size, kernel);
        testCostCuts(platform, rank, size, kernel);
        testMovingCuts(platform, rank, size, kernel, "PairWork");
        testMovingCuts(platform, rank, size, kernel, "CommunicationAware");
        testCells(platform, rank, size, kernel);
        testOverlap(platform, rank, size, kernel);
        if (platform.getPropertyDefaultValue("Threads") != "1")
            testThreadBuffers(platform, rank, kernel);
        testLennardJones(platform, rank, size, kernel);
        testSkin(platform, rank, size, kernel);
        testMigrationRepair(platform, rank, size, kernel);
        testRemoteMigration(platform, rank, size, kernel);
        testHaloPromotion(platform, rank, size, kernel);
    }
    testLocalHalo(platform, rank, size);
}
