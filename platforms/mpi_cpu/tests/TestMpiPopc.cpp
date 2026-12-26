#include "MpiTestUtils.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/System.h"
#include "openmm/TabulatedFunction.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

namespace {
constexpr int countBeads = 640;
constexpr int masks[] = {2, 4, 6, 8, 10, 12, 14}; // All nonempty selections of groups 1-3.
constexpr int both = State::Energy | State::Forces;

// Do not let a root-only I/O or comparison failure strand another rank
// in the next getState() call.
template<class F>
void checkTogether(F operation) {
    int failed = 0;
    try {
        operation();
    }
    catch (const exception& e) {
        cerr << e.what() << endl;
        failed = 1;
    }
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (failed)
        throw runtime_error("POPC validation failed");
}

struct Result {
    double energy;
    vector<Vec3> forces;
};

struct Snapshot {
    string label;
    vector<Vec3> positions;
    map<int, Result> expected;
};

double error(double a, double b) {
    if (!isfinite(a-b))
        throw runtime_error("Nonfinite POPC result");
    return abs(a-b);
}

double maxError(const vector<Vec3>& a, const vector<Vec3>& b) {
    if (a.size() != countBeads || b.size() != countBeads)
        throw runtime_error("Incomplete POPC state");
    double result = 0;
    for (int i = 0; i < countBeads; i++)
        for (int k = 0; k < 3; k++)
            result = max(result, error(a[i][k], b[i][k]));
    return result;
}

struct Errors {
    double energy = 0, force = 0;

    void compare(const State& state, const Result& snapshot) {
        if (state.getDataTypes() & State::Energy)
            energy = max(energy, error(state.getPotentialEnergy(), snapshot.energy));
        if (state.getDataTypes() & State::Forces)
            force = max(force, maxError(state.getForces(), snapshot.forces));
    }

    void check(const string& label, bool mixed = false) const {
        if (energy > (mixed ? 5e-3 : 1e-6) || force > (mixed ? 5e-3 : 1e-5))
            throw runtime_error(label+" differs from saved Reference results (energy "+to_string(energy)+
                                ", max force component "+to_string(force)+")");
    }
};

struct TrajectoryErrors {
    double energy = 0, kinetic = 0, force = 0, position = 0, velocity = 0;

    void compare(const State& state, const State& other) {
        if (state.getStepCount() != other.getStepCount() || error(state.getTime(), other.getTime()) > 1e-14)
            throw runtime_error("POPC trajectory time or step count mismatch");
        energy = max(energy, error(state.getPotentialEnergy(), other.getPotentialEnergy()));
        kinetic = max(kinetic, error(state.getKineticEnergy(), other.getKineticEnergy()));
        force = max(force, maxError(state.getForces(), other.getForces()));
        position = max(position, maxError(state.getPositions(), other.getPositions()));
        velocity = max(velocity, maxError(state.getVelocities(), other.getVelocities()));
    }
};

void testTrajectory(MpiCpuPlatform& platform, int rank, int size, System& system, const Snapshot& input,
                    const string& kernel) {
    constexpr int steps = 12;
    constexpr int fields = both | State::Positions | State::Velocities;
    VerletIntegrator verlet(0.001), refVerlet(0.001), cpuVerlet(0.001);
    Context mpi(system, verlet, platform, {{"NonbondedKernel", kernel}});
    platform.recordPairs(mpi, true);
    vector<Vec3> velocities;
    unique_ptr<Context> reference, cpu;
    checkTogether([&] {
        if (rank != 0)
            return;
        if (input.label != "input")
            throw runtime_error("Unexpected initial POPC frame");
        // Drive angle centers through the half-box and one-third-box
        // slab boundaries without moving any bead in the input snapshot.
        velocities.resize(countBeads);
        velocities[152][0] = -0.75;
        velocities[603][0] = 0.25;
        reference.reset(new Context(system, refVerlet, Platform::getPlatformByName("Reference")));
        cpu.reset(new Context(system, cpuVerlet, Platform::getPlatformByName("CPU"), {{"Threads", "1"}}));
        for (auto* context : {reference.get(), cpu.get()}) {
            context->setPositions(input.positions);
            context->setVelocities(velocities);
        }
    });
    mpi.setPositions(input.positions);
    mpi.setVelocities(velocities);
    const auto& stats = platform.getPairDiagnostics(mpi);
    size_t initialUpdates = stats.bondOwnerUpdates;
    // The same initial velocities are used at every rank count.
    int center = size == 3 ? 603 : 152;
    auto ownsCenter = [&] {
        auto ids = platform.getOwnedIds(mpi);
        return find(ids.begin(), ids.end(), center) != ids.end();
    };
    bool initialOwner = ownsCenter();
    TrajectoryErrors refErrors, cpuErrors;
    for (int step = 0; step <= steps; step++) {
        if (step > 0)
            verlet.step(1);
        auto state = mpi.getState(fields);
        verifyBonded(platform, mpi, -1);
        verifyPairs(platform, mpi, state, rank, size, -1);
        checkTogether([&] {
            if (rank != 0)
                return;
            if (step > 0) {
                refVerlet.step(1);
                cpuVerlet.step(1);
            }
            refErrors.compare(state, reference->getState(fields));
            cpuErrors.compare(state, cpu->getState(fields));
        });
    }
    size_t migrations = stats.bondOwnerUpdates-initialUpdates;
    checkTogether([&] {
        if (stats.builds != 1 || (size > 1 && stats.repairs == 0))
            throw runtime_error("POPC migration should reuse the nonbonded list within the skin");
        if (size > 1 && (migrations == 0 || stats.bondBuilds < 2 || (initialOwner && ownsCenter())))
            throw runtime_error("Expected POPC angle center migration and bonded route rebuild");
        if (rank != 0)
            return;
        auto report = [&](const string& name, const TrajectoryErrors& result, const TrajectoryErrors& limit) {
            cout << "POPC trajectory kernel=" << kernel << " ranks=" << size << " threads=" << platform.getPropertyValue(mpi, "Threads")
                 << " overlap=" << platform.getPropertyValue(mpi, "OverlapHalo")
                 << " steps=" << steps << " migrations=" << migrations
                 << " builds=" << stats.builds << " repairs=" << stats.repairs << " bondBuilds=" << stats.bondBuilds
                 << " against=" << name << " energyError=" << result.energy
                 << " kineticError=" << result.kinetic << " forceError=" << result.force
                 << " positionError=" << result.position << " velocityError=" << result.velocity << endl;
            if (result.energy > limit.energy || result.kinetic > limit.kinetic || result.force > limit.force ||
                    result.position > limit.position || result.velocity > limit.velocity)
                throw runtime_error("POPC trajectory differs from "+name);
        };
        // Absolute limits for potential, kinetic, force, position and velocity.
        const TrajectoryErrors mixed = {5e-3, 1e-4, 5e-3, 1e-8, 1e-6};
        const TrajectoryErrors scalar = {1e-8, 1e-9, 1e-8, 1e-10, 1e-9};
        report("Reference", refErrors, kernel == "CpuVector" ? mixed : scalar);
        report("CPU", cpuErrors, mixed);
    });
}
}

void testMpiPopc(MpiCpuPlatform& platform, int rank, int size, const string& directory) {
    unique_ptr<System> system;
    vector<Snapshot> frames(3);
    checkTogether([&] {
        ifstream xml(directory+"/system.xml");
        if (!xml)
            throw runtime_error("Cannot read POPC system.xml");
        system.reset(XmlSerializer::deserialize<System>(xml));
        if (system->getNumParticles() != countBeads || system->getNumForces() != 3 ||
                !dynamic_cast<HarmonicBondForce*>(&system->getForce(0)) ||
                !dynamic_cast<HarmonicAngleForce*>(&system->getForce(1)))
            throw runtime_error("Unexpected POPC system");
        const auto& bonds = dynamic_cast<const HarmonicBondForce&>(system->getForce(0));
        if (bonds.getNumBonds() != 512 || bonds.getForceGroup() != 1 || !bonds.usesPeriodicBoundaryConditions())
            throw runtime_error("Unexpected POPC harmonic bonds");
        const auto& angles = dynamic_cast<const HarmonicAngleForce&>(system->getForce(1));
        if (angles.getNumAngles() != 384 || angles.getForceGroup() != 2 || !angles.usesPeriodicBoundaryConditions())
            throw runtime_error("Unexpected POPC harmonic angles");
        const auto& term = dynamic_cast<const CustomNonbondedForce&>(system->getForce(2));
        if (term.getForceGroup() != 3 || term.getNumExclusions() != 896 || term.getNumTabulatedFunctions() != 1)
            throw runtime_error("Unexpected POPC nonbonded term");
        if (rank == 0) {
            int nx, ny;
            vector<double> values;
            dynamic_cast<const Discrete2DFunction&>(term.getTabulatedFunction(0)).getFunctionParameters(nx, ny, values);
            cout << "POPC table=" << nx << "x" << ny << " tableValueBytes=" << values.size()*sizeof(double) << endl;
            if (nx != 4 || ny != 4)
                throw runtime_error("Unexpected POPC table size");
            ifstream input(directory+"/full_frames.txt");
            if (!input)
                throw runtime_error("Cannot read full_frames.txt. Rerun prepare_popc.py");
            input.exceptions(ios::badbit | ios::failbit);
            for (auto& frame : frames) {
                input >> frame.label;
                frame.positions.resize(countBeads);
                for (auto& x : frame.positions)
                    input >> x[0] >> x[1] >> x[2];
                for (int mask : masks) {
                    int savedMask;
                    auto& result = frame.expected[mask];
                    input >> savedMask >> result.energy;
                    if (mask != savedMask)
                        throw runtime_error("Unexpected POPC force selection");
                    result.forces.resize(countBeads);
                    for (auto& f : result.forces)
                        input >> f[0] >> f[1] >> f[2];
                }
            }
        }
    });

    checkTogether([&] {
        if (rank != 0)
            return;
        for (string name : {"Reference", "CPU"}) {
            VerletIntegrator verlet(0.001);
            map<string, string> properties;
            if (name == "CPU")
                properties["Threads"] = "1";
            Context context(*system, verlet, Platform::getPlatformByName(name), properties);
            Errors errors;
            for (const auto& frame : frames) {
                context.setPositions(frame.positions);
                for (int mask : masks)
                    errors.compare(context.getState(both, false, mask), frame.expected.at(mask));
            }
            cout << "POPC " << name << " maxEnergyError=" << errors.energy << " maxForceError=" << errors.force << endl;
            if (name == "Reference")
                errors.check(name);
        }
    });

    auto testFrameSet = [&](const string& kernel, const string& scale) {
        VerletIntegrator verlet(0.001);
        Context context(*system, verlet, platform, {{"CellScale", scale}, {"NonbondedKernel", kernel}});
        platform.recordPairs(context, true);
        int builds = 0;
        for (const auto& frame : frames) {
            context.setPositions(frame.positions);
            builds++;
            for (int mask : masks) {
                bool nonbonded = mask & (1<<3);
                bool bonded = mask & ((1<<1) | (1<<2));
                auto state = context.getState(both | State::Positions, false, mask);
                verifyPairs(platform, context, state, rank, size, mask);
                verifyBonded(platform, context, mask);
                auto energy = context.getState(State::Energy, false, mask);
                auto forces = context.getState(State::Forces, false, mask);
                const auto& stats = platform.getPairDiagnostics(context);
                int totals[] = {nonbonded ? int(stats.candidates) : 0, int(stats.evaluated.size()), nonbonded ? stats.ghosts : 0,
                                int(stats.evaluatedBonds.size()), int(stats.evaluatedAngles.size()), bonded ? stats.bondGhosts : 0};
                MPI_Allreduce(MPI_IN_PLACE, totals, 6, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                checkTogether([&] {
                    if (stats.builds != (nonbonded ? builds : builds-1))
                        throw runtime_error("Unexpected POPC neighbor list rebuild");
                    if (rank != 0)
                        return;
                    Errors errors;
                    for (const State* result : {&state, &energy, &forces})
                        errors.compare(*result, frame.expected.at(mask));
                    cout << "POPC " << frame.label << " kernel=" << kernel << " ranks=" << size
                         << " threads=" << platform.getPropertyValue(context, "Threads") << " cellScale=" << scale
                         << " overlap=" << platform.getPropertyValue(context, "OverlapHalo")
                         << " mask=" << mask << " bonds=" << totals[3] << " angles=" << totals[4] << " bondGhosts=" << totals[5]
                         << " candidates=" << totals[0] << " pairs=" << totals[1] << " ghosts=" << totals[2]
                         << " builds=" << stats.builds << " bondBuilds=" << stats.bondBuilds
                         << " ownerBytes=" << stats.bondOwnerBytes << " ownerUpdates=" << stats.bondOwnerUpdates
                         << " energyError=" << errors.energy << " forceError=" << errors.force << endl;
                    errors.check(frame.label, nonbonded && kernel == "CpuVector");
                });
            }
        }
    };
    for (string kernel : {"Scalar", "CpuVector"}) {
        for (string scale : {"0.5", "1", "2"})
            testFrameSet(kernel, scale);
        testTrajectory(platform, rank, size, *system, frames.front(), kernel);
    }
}
