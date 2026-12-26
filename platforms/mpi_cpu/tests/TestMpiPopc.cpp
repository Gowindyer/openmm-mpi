#include "MpiTestUtils.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/TabulatedFunction.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <memory>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

namespace {
constexpr int countBeads = 640;
constexpr int masks[] = {1<<1, 1<<3, (1<<1) | (1<<3)};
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
    Result expected[3]; // Harmonic bonds, nonbonded term and their sum.
};

struct Errors {
    double energy = 0, force = 0;

    void compare(const State& state, const Result& snapshot) {
        if (state.getDataTypes() & State::Energy) {
            double delta = abs(state.getPotentialEnergy()-snapshot.energy);
            if (!isfinite(delta))
                throw runtime_error("Nonfinite POPC energy error");
            energy = max(energy, delta);
        }
        if (state.getDataTypes() & State::Forces) {
            const auto& actual = state.getForces();
            if (actual.size() != countBeads)
                throw runtime_error("Incomplete POPC forces");
            for (int i = 0; i < countBeads; i++)
                for (int k = 0; k < 3; k++) {
                    double delta = abs(actual[i][k]-snapshot.forces[i][k]);
                    if (!isfinite(delta))
                        throw runtime_error("Nonfinite POPC force error");
                    force = max(force, delta);
                }
        }
    }

    void check(const string& label) const {
        if (energy > 1e-6 || force > 1e-5)
            throw runtime_error(label+" differs from saved Reference results (energy "+to_string(energy)+
                                ", max force component "+to_string(force)+")");
    }
};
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
        const auto& term = dynamic_cast<const CustomNonbondedForce&>(system->getForce(2));
        if (term.getForceGroup() != 3 || term.getNumExclusions() != 896 || term.getNumTabulatedFunctions() != 1)
            throw runtime_error("Unexpected POPC nonbonded term");
        if (rank == 0) {
            int nx, ny;
            vector<double> values;
            dynamic_cast<const Discrete2DFunction&>(term.getTabulatedFunction(0)).getFunctionParameters(nx, ny, values);
            cout << "POPC table=" << nx << "x" << ny << " tableValueBytes=" << values.size()*sizeof(double) << endl;
            ifstream input(directory+"/bonded_frames.txt");
            if (!input)
                throw runtime_error("Cannot read bonded_frames.txt. Rerun prepare_popc.py");
            input.exceptions(ios::badbit | ios::failbit);
            for (auto& frame : frames) {
                auto& expected = frame.expected;
                input >> frame.label >> expected[0].energy >> expected[1].energy;
                expected[2].energy = expected[0].energy+expected[1].energy;
                frame.positions.resize(countBeads);
                for (auto& result : expected)
                    result.forces.resize(countBeads);
                for (int i = 0; i < countBeads; i++) {
                    auto& x = frame.positions[i];
                    input >> x[0] >> x[1] >> x[2];
                    for (int j = 0; j < 2; j++) {
                        auto& f = expected[j].forces[i];
                        input >> f[0] >> f[1] >> f[2];
                    }
                    expected[2].forces[i] = expected[0].forces[i]+expected[1].forces[i];
                }
            }
        }
    });

    // The angle term is still unsupported. Remove only that term for
    // the static projection after rejecting the unmodified model.
    bool rejected = false;
    try {
        VerletIntegrator verlet(0.001);
        Context full(*system, verlet, platform);
    }
    catch (const OpenMMException& e) {
        rejected = string(e.what()).find("HarmonicAngleForce") != string::npos;
    }
    if (!rejected)
        throw runtime_error("Expected rejection of the full bonded POPC system");
    system->removeForce(1);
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
                for (int j = 0; j < 3; j++)
                    errors.compare(context.getState(both, false, masks[j]), frame.expected[j]);
            }
            cout << "POPC " << name << " maxEnergyError=" << errors.energy << " maxForceError=" << errors.force << endl;
            if (name == "Reference")
                errors.check(name);
        }
    });

    for (string scale : {"0.5", "1", "2"}) {
        VerletIntegrator verlet(0.001);
        Context context(*system, verlet, platform, {{"CellScale", scale}});
        platform.recordPairs(context, true);
        int builds = 0;
        for (const auto& frame : frames) {
            context.setPositions(frame.positions);
            builds++;
            for (int j = 0; j < 3; j++) {
                int mask = masks[j];
                auto state = context.getState(both | State::Positions, false, mask);
                verifyPairs(platform, context, state, rank, size, mask);
                verifyBonds(platform, context, mask);
                auto energy = context.getState(State::Energy, false, mask);
                auto forces = context.getState(State::Forces, false, mask);
                const auto& stats = platform.getPairDiagnostics(context);
                int totals[] = {j == 0 ? 0 : int(stats.candidates), int(stats.evaluated.size()), j == 0 ? 0 : stats.ghosts,
                                int(stats.evaluatedBonds.size()), j == 1 ? 0 : stats.bondGhosts};
                MPI_Allreduce(MPI_IN_PLACE, totals, 5, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
                checkTogether([&] {
                    if (stats.builds != (j == 0 ? builds-1 : builds))
                        throw runtime_error("Unexpected POPC neighbor list rebuild");
                    if (rank != 0)
                        return;
                    Errors errors;
                    for (const State* result : {&state, &energy, &forces})
                        errors.compare(*result, frame.expected[j]);
                    cout << "POPC " << frame.label << " ranks=" << size << " cellScale=" << scale
                         << " mask=" << mask << " bonds=" << totals[3] << " bondGhosts=" << totals[4]
                         << " candidates=" << totals[0] << " pairs=" << totals[1] << " ghosts=" << totals[2]
                         << " builds=" << stats.builds << " bondBuilds=" << stats.bondBuilds
                         << " ownerBytes=" << stats.bondOwnerBytes << " ownerUpdates=" << stats.bondOwnerUpdates
                         << " energyError=" << errors.energy << " forceError=" << errors.force << endl;
                    errors.check(frame.label);
                });
            }
        }
    }
}
