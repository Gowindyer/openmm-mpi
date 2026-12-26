#include "MpiCpuPlatform.h"
#include "openmm/Context.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/LangevinMiddleIntegrator.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

void testMpiPairs(MpiCpuPlatform& platform, int rank, int size);
void testMpiBonds(MpiCpuPlatform& platform, int rank, int size);
void testMpiPopc(MpiCpuPlatform& platform, int rank, int size, const string& directory);

namespace {
int rankId, ranks;
const double dt = 0.125;
const int fields = State::Positions | State::Velocities | State::Forces | State::Energy;

void require(bool result, const string& message) {
    if (!result)
        throw runtime_error(message);
}

void closeEnough(double actual, double expected) {
    require(abs(actual-expected) <= 1e-11*max(1.0, abs(expected)),
            "CPU mismatch: "+to_string(actual)+" vs "+to_string(expected));
}

void setup(System& system, int n) {
    system.setDefaultPeriodicBoxVectors(Vec3(8, 0, 0), Vec3(0, 6, 0), Vec3(0, 0, 4));
    for (int i = 0; i < n; i++)
        system.addParticle(1.0+(i%11));
}

template<class F>
void expectFailure(F operation, const string& reason) {
    int caught = 0;
    try {
        operation();
    }
    catch (const OpenMMException& e) {
        caught = string(e.what()).find(reason) != string::npos;
        if (!caught)
            cerr << "Unexpected exception: " << e.what() << endl;
    }
    MPI_Allreduce(MPI_IN_PLACE, &caught, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    require(caught == ranks, "Expected collective rejection: "+reason);
}

void testPreflight(Platform& platform) {
    bool last = (rankId == ranks-1);
    auto reject = [&](const string& issue, auto change) {
        System system;
        setup(system, 5);
        VerletIntegrator verlet(dt);
        map<string, string> properties;
        if (last)
            change(system, verlet, properties);
        expectFailure([&] { Context context(system, verlet, platform, properties); }, issue);
    };
    reject("Force", [](System& s, auto&, auto&) { s.addForce(new CustomNonbondedForce("r")); });
    reject("constraints", [](System& s, auto&, auto&) { s.addConstraint(0, 0, 1); });
    reject("properties", [](auto&, auto&, auto& p) { p["Invalid"] = "1"; });
    reject("NonbondedKernel", [](auto&, auto&, auto& p) { p["NonbondedKernel"] = "Unknown"; });
    reject("OverlapHalo", [](auto&, auto&, auto& p) { p["OverlapHalo"] = "sometimes"; });
    reject("LoadBalance", [](auto&, auto&, auto& p) { p["LoadBalance"] = "auto"; });
    for (const string value : {"", "-1", "0", "3.5", "2x", "99999999999999999999"})
        reject("BalanceInterval", [&](auto&, auto&, auto& p) { p["BalanceInterval"] = value; });
    for (const string value : {"", "-1", "0", "3.5", "2x", "99999999999999999999"})
        reject("Threads", [&](auto&, auto&, auto& p) { p["Threads"] = value; });
    reject("positive", [](System& s, auto&, auto&) { s.setParticleMass(0, 0); });
    reject("orthorhombic", [](System& s, auto&, auto&) {
        s.setDefaultPeriodicBoxVectors(Vec3(8, 0, 0), Vec3(1, 6, 0), Vec3(0, 0, 4));
    });
    if (ranks > 1) {
        reject("counts differ", [](System& s, auto&, auto&) { s.addParticle(2); });
        reject("settings differ", [](System& s, auto&, auto&) { s.setParticleMass(3, 7); });
        reject("settings differ", [](auto&, auto& v, auto&) { v.setStepSize(0.002); });
        reject("settings differ", [](auto&, auto&, auto& p) { p["NonbondedKernel"] = "CpuVector"; });
        reject("settings differ", [](auto&, auto&, auto& p) { p["LoadBalance"] = "PairWork"; });
        reject("settings differ", [](auto&, auto&, auto& p) { p["LoadBalance"] = "CommunicationAware"; });
        reject("settings differ", [](auto&, auto&, auto& p) { p["BalanceInterval"] = "1"; });
        reject("settings differ", [&](auto&, auto&, auto& p) {
            p["OverlapHalo"] = platform.getPropertyDefaultValue("OverlapHalo") == "true" ? "false" : "true";
        });
        if (platform.getPropertyDefaultValue("Threads") != "1")
            reject("settings differ", [](auto&, auto&, auto& p) { p["Threads"] = "1"; });
    }
    System system;
    setup(system, 5);
    VerletIntegrator verlet(dt);
    LangevinMiddleIntegrator stochastic(300, 1, dt);
    Integrator& integrator = last ? static_cast<Integrator&>(stochastic) : static_cast<Integrator&>(verlet);
    expectFailure([&] { Context context(system, integrator, platform); }, "VerletIntegrator");
    unique_ptr<Context> previous;
    if (last)
        previous.reset(new Context(system, verlet, Platform::getPlatformByName("Reference")));
    expectFailure([&] { Context context(system, verlet, platform); }, "already bound");
}

void compare(const State& state, const Context* cpu, bool wrap) {
    if (rankId != 0) {
        require(state.getPositions().empty() && state.getVelocities().empty() && state.getForces().empty(),
                "Non-root state contains global arrays");
        return;
    }
    State ref = cpu->getState(fields, wrap);
    require(state.getStepCount() == ref.getStepCount(), "Step count mismatch");
    closeEnough(state.getTime(), ref.getTime());
    closeEnough(state.getPotentialEnergy(), ref.getPotentialEnergy());
    closeEnough(state.getKineticEnergy(), ref.getKineticEnergy());
    auto n = ref.getPositions().size();
    require(state.getPositions().size() == n && state.getVelocities().size() == n &&
            state.getForces().size() == n, "Incomplete root state");
    for (size_t i = 0; i < n; i++)
        for (int j = 0; j < 3; j++) {
            closeEnough(state.getPositions()[i][j], ref.getPositions()[i][j]);
            closeEnough(state.getVelocities()[i][j], ref.getVelocities()[i][j]);
            closeEnough(state.getForces()[i][j], ref.getForces()[i][j]);
        }
}

void testTrajectory(MpiCpuPlatform& platform) {
    System system;
    setup(system, 17);
    VerletIntegrator verlet(dt), cpuVerlet(dt);
    Context context(system, verlet, platform);
    unique_ptr<Context> cpu;
    vector<Vec3> pos, vel;
    if (rankId == 0) {
        cpu.reset(new Context(system, cpuVerlet, Platform::getPlatformByName("CPU"), {{"Threads", "1"}}));
        for (int i = 0; i < system.getNumParticles(); i++) {
            pos.emplace_back(0.5*i, 0.25*i, -0.125*i);
            vel.emplace_back(i == 0 ? -1 : (i == 1 ? 108 : (i%5)-2), 0.125*i, 1.0-i);
        }
        cpu->setPositions(pos);
        cpu->setVelocities(vel);
    }
    expectFailure([&] { context.setPositions({}); }, "one finite vector");
    expectFailure([&] { verlet.step(1); }, "positions have not been set");
    context.setVelocities(vel);
    context.setPositions(pos);
    vector<Vec3> bad = vel;
    if (rankId == ranks-1)
        bad.emplace_back();
    expectFailure([&] { context.setVelocities(bad); }, "one finite vector");
    if (rankId == ranks-1)
        verlet.setStepSize(ranks == 1 ? 0 : 2*dt);
    expectFailure([&] { verlet.step(1); }, "same finite positive step size");
    verlet.setStepSize(dt);
    for (int step = 0; step <= 24; step++) {
        bool wrap = (step%3 == 1);
        compare(context.getState(fields, wrap), cpu.get(), wrap);
        // Independent owner oracle from the initial condition and elapsed time.
        vector<int> expected;
        for (int i = 0; i < system.getNumParticles(); i++) {
            double x = 0.5*i + dt*step*(i == 0 ? -1 : (i == 1 ? 108 : (i%5)-2));
            double fraction = x/8-floor(x/8);
            if (int(fraction*ranks) == rankId)
                expected.push_back(i);
        }
        auto ids = platform.getOwnedIds(context);
        sort(ids.begin(), ids.end());
        require(ids == expected, "Missing, duplicated or misplaced particle at step "+to_string(step));
        if (step < 24) {
            verlet.step(1);
            if (cpu)
                cpuVerlet.step(1);
        }
    }
    // Reassign positions after migration, retaining current velocities by global ID.
    context.setPositions(pos);
    if (cpu)
        cpu->setPositions(pos);
    compare(context.getState(fields), cpu.get(), false);
    context.setVelocitiesToTemperature(310, 1234);
    if (cpu)
        cpu->setVelocitiesToTemperature(310, 1234);
    compare(context.getState(fields), cpu.get(), false);
}

void testMemory(MpiCpuPlatform& platform, int n) {
    System system;
    setup(system, n);
    VerletIntegrator verlet(dt);
    Context context(system, verlet, platform);
    vector<Vec3> positions;
    if (rankId == 0)
        positions.resize(n);
    // An empty rank still participates, then receives particles again.
    context.setPositions(positions);
    verlet.step(1);
    require(platform.getOwnedIds(context).size() == (rankId == 0 ? n : 0), "Unexpected dense ownership");
    if (rankId != 0)
        require(platform.getParticleStorageBytes(context) == 0, "Empty rank retained particle storage");
    for (int i = 0; i < (int) positions.size(); i++)
        positions[i][0] = 8*(i+0.5)/n;
    context.setPositions(positions);
    verlet.step(2);
    auto bytes = platform.getParticleStorageBytes(context);
    size_t localCount = platform.getOwnedIds(context).size();
    require(localCount == n/ranks || localCount == (n+ranks-1)/ranks, "Uneven ownership");
    require(bytes == sizeof(MpiCpuData::Particle)*localCount, "Particle storage did not shrink to local size");
    auto state = context.getState(State::Velocities);
    for (const auto& velocity : state.getVelocities())
        require(velocity == Vec3(), "Initial velocity is not zero");
    if (rankId == 0)
        cout << "N=" << n << " ranks=" << ranks << " owned on rank 0=" << localCount
             << " persistent particle bytes/rank=" << bytes << endl;
}
}

int main(int argc, char** argv) {
    int provided;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rankId);
    MPI_Comm_size(MPI_COMM_WORLD, &ranks);
    try {
        require(argc >= 3 && argc <= 7, "Expected plugin paths, optional --overlap, --threads N and optional POPC directory");
        Platform::loadPluginLibrary(argv[1]);
        Platform::loadPluginLibrary(argv[2]);
        auto& platform = dynamic_cast<MpiCpuPlatform&>(Platform::getPlatformByName("MpiCpu"));
        require(platform.getPropertyDefaultValue("Threads") == "1", "Unexpected default MPI thread count");
        require(platform.getPropertyDefaultValue("OverlapHalo") == "false", "Overlap must default to disabled");
        require(platform.getPropertyDefaultValue("LoadBalance") == "Off" &&
                platform.getPropertyDefaultValue("BalanceInterval") == "100", "Unexpected load balance defaults");
        int next = 3;
        if (argc > next && string(argv[next]) == "--overlap") {
            platform.setPropertyDefaultValue("OverlapHalo", "true");
            next++;
        }
        if (argc > next+1 && string(argv[next]) == "--threads") {
            platform.setPropertyDefaultValue("Threads", argv[next+1]);
            next += 2;
        }
        require(argc == next || argc == next+1, "Invalid test options");
        if (argc == next+1)
            testMpiPopc(platform, rankId, ranks, argv[next]);
        else {
            testPreflight(platform);
            testTrajectory(platform);
            testMemory(platform, 1024);
            testMemory(platform, 65536);
            testMpiPairs(platform, rankId, ranks);
            testMpiBonds(platform, rankId, ranks);
        }
        if (rankId == 0)
            cout << "MpiCpu tests passed" << endl;
    }
    catch (const exception& e) {
        cerr << "Rank " << rankId << ": " << e.what() << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
