#include "MpiCpuPlatform.h"
#include "openmm/Context.h"
#include "openmm/CustomNonbondedForce.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/serialization/XmlSerializer.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace OpenMM;
using namespace std;

namespace {
constexpr int beads = 640;
constexpr int pairsPerTile = 19596;
constexpr int dilutePairsPerTile = 4795;

void require(bool ok, const string& message) {
    if (!ok)
        throw runtime_error(message);
}

Vec3 rotateSheet(const Vec3& v) {
    return Vec3(v[2], v[0], v[1]);
}

// Each lipid is a consecutive group of five beads. Split the 128 lipids
// into four separated groups without stretching any bond or angle.
double diluteShift(int bead) {
    return 10.0*((bead/5)%4)-5.0;
}

void diluteReference(const System& system, vector<Vec3> pos, double& energy, vector<Vec3>& forces) {
    VerletIntegrator integrator(0.001);
    Context reference(system, integrator, Platform::getPlatformByName("Reference"));
    Vec3 a, b, c;
    system.getDefaultPeriodicBoxVectors(a, b, c);
    reference.setPeriodicBoxVectors(a, b, c*2);
    for (int i = 0; i < beads; i++)
        pos[i][2] += diluteShift(i);
    reference.setPositions(pos);
    auto state = reference.getState(State::Forces | State::Energy);
    energy = 0.5*(energy+state.getPotentialEnergy());
    for (auto& f : state.getForces())
        forces.push_back(f);
}

// Append copies to the original System to preserve the expression, globals,
// table, force groups, exclusions and periodicity of the pinned fixture.
void tile(System& system, int side, vector<Vec3>& positions, const string& layout, int layers) {
    require(system.getNumParticles() == beads && system.getNumForces() == 3, "Unexpected POPC System");
    auto& bonds = dynamic_cast<HarmonicBondForce&>(system.getForce(0));
    auto& angles = dynamic_cast<HarmonicAngleForce&>(system.getForce(1));
    auto& pairs = dynamic_cast<CustomNonbondedForce&>(system.getForce(2));
    int nb = bonds.getNumBonds(), na = angles.getNumAngles(), ne = pairs.getNumExclusions();
    require(nb == 512 && na == 384 && ne == 896 && pairs.getNumParticles() == beads, "Unexpected POPC topology");
    Vec3 a, b, c;
    system.getDefaultPeriodicBoxVectors(a, b, c);
    system.setDefaultPeriodicBoxVectors(a*side, b*side, c);
    vector<double> values;
    for (int copy = 1; copy < layers*side*side; copy++) {
        int offset = beads*copy;
        Vec3 shift = a*(copy%side)+b*((copy/side)%side);
        for (int i = 0; i < beads; i++) {
            system.addParticle(system.getParticleMass(i));
            pairs.getParticleParameters(i, values);
            pairs.addParticle(values);
            if (!positions.empty())
                positions.push_back(positions[i]+shift);
        }
        for (int i = 0; i < nb; i++) {
            int x, y;
            double r, k;
            bonds.getBondParameters(i, x, y, r, k);
            bonds.addBond(x+offset, y+offset, r, k);
        }
        for (int i = 0; i < na; i++) {
            int x, y, z;
            double theta, k;
            angles.getAngleParameters(i, x, y, z, theta, k);
            angles.addAngle(x+offset, y+offset, z+offset, theta, k);
        }
        for (int i = 0; i < ne; i++) {
            int x, y;
            pairs.getExclusionParticles(i, x, y);
            pairs.addExclusion(x+offset, y+offset);
        }
    }
    if (layers > 1) {
        // Rotate complete independent bilayers so their normals lie along
        // the partition axis. Keep the same box and topology in both cases.
        system.setDefaultPeriodicBoxVectors(Vec3(2*layers*c[2], 0, 0), Vec3(0, a[0]*side, 0), Vec3(0, 0, b[1]*side));
        for (size_t i = 0; i < positions.size(); i++) {
            int layer = i/(beads*side*side);
            // Seam splits the first bilayer at the periodic boundary.
            double offset = c[2]*layer*(layout == "Even" || layout == "Mixed" ? 2 : 1);
            if (layout == "Seam")
                offset -= 0.5*c[2];
            if (layout == "Mixed" && layer >= layers/2)
                offset += diluteShift(i%beads);
            positions[i] = rotateSheet(positions[i])+Vec3(offset, 0, 0);
        }
    }
}

void run(int argc, char** argv, int rank, int ranks) {
    require((argc >= 10 && argc <= 13) || argc == 16,
            "Expected plugin paths, fixture, tiles, warmup, steps, repeats, drift, CPU threads, optional kernel, threads, "
            "OverlapHalo and optional layout, LoadBalance, BalanceInterval");
    Platform::loadPluginLibrary(argv[1]);
    Platform::loadPluginLibrary(argv[2]);
    string directory = argv[3];
    int side = stoi(argv[4]), warmup = stoi(argv[5]), steps = stoi(argv[6]), repeats = stoi(argv[7]);
    double drift = stod(argv[8]);
    int threads = stoi(argv[9]);
    string kernel = threads ? "CPU" : (argc >= 11 ? argv[10] : "Scalar");
    string layout = argc == 16 ? argv[13] : "Sheet";
    string balance = argc == 16 ? argv[14] : "Off";
    string interval = argc == 16 ? argv[15] : "100";
    require(layout == "Sheet" || layout == "Even" || layout == "Cluster" || layout == "Seam" || layout == "Mixed",
            "Unknown sheet layout");
    int layers = layout == "Sheet" ? 1 : 8;
    require(!threads || argc == 10, "Only MPI runs accept kernel and worker options");
    require(side > 0 && side <= 128 && warmup > 0 && steps > 0 && repeats > 0 && isfinite(drift), "Invalid workload");
    require(threads >= 0 && (threads == 0 || ranks == 1), "Run CPU with a single rank");
    int copies = layers*side*side;
    ifstream xml(directory+"/system.xml");
    require(bool(xml), "Cannot read system.xml");
    unique_ptr<System> system(XmlSerializer::deserialize<System>(xml));
    double refEnergy = 0;
    vector<Vec3> positions, refForces;
    if (rank == 0) {
        ifstream input(directory+"/full_frames.txt");
        require(bool(input), "Run prepare_popc.py first");
        input.exceptions(ios::badbit | ios::failbit);
        string label;
        input >> label;
        require(label == "input", "Unexpected POPC input frame");
        positions.reserve(copies*beads);
        positions.resize(beads);
        refForces.resize(beads);
        for (auto& p : positions)
            input >> p[0] >> p[1] >> p[2];
        for (int mask = 2; mask <= 14; mask += 2) {
            int saved;
            input >> saved >> refEnergy;
            require(saved == mask, "Unexpected POPC force mask");
            for (auto& f : refForces)
                input >> f[0] >> f[1] >> f[2];
        }
    }
    if (layout == "Mixed" && rank == 0)
        diluteReference(*system, positions, refEnergy, refForces);
    tile(*system, side, positions, layout, layers);
    if (layers > 1)
        for (auto& f : refForces)
            f = rotateSheet(f);
    vector<Vec3> velocities(positions.size(), Vec3(drift, 0, 0));
    auto& mpi = dynamic_cast<MpiCpuPlatform&>(Platform::getPlatformByName("MpiCpu"));
    auto& platform = Platform::getPlatformByName(threads ? "CPU" : "MpiCpu");
    map<string, string> properties;
    if (threads)
        properties["Threads"] = to_string(threads);
    else {
        properties["NonbondedKernel"] = kernel;
        properties["Threads"] = argc >= 12 ? argv[11] : "1";
        properties["LoadBalance"] = balance;
        properties["BalanceInterval"] = interval;
        if (argc >= 13)
            properties["OverlapHalo"] = argv[12];
    }
    VerletIntegrator verlet(0.001);
    Context context(*system, verlet, platform, properties);
    int workers = stoi(platform.getPropertyValue(context, "Threads"));
    bool overlap = !threads && platform.getPropertyValue(context, "OverlapHalo") == "true";
    context.setPositions(positions);
    double energyError = 0, forceError = 0;
    {
        if (!threads)
            mpi.startProfiling(context);
        State initial = context.getState(State::Forces | State::Energy);
        if (!threads) {
            unsigned long long count = mpi.stopProfiling(context).pairs;
            MPI_Allreduce(MPI_IN_PLACE, &count, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
            unsigned long long expected = (unsigned long long) pairsPerTile*copies;
            if (layout == "Mixed")
                expected -= (unsigned long long) (pairsPerTile-dilutePairsPerTile)*(copies/2);
            require(count == expected, "Incorrect pair coverage across tiles");
        }
        if (rank == 0) {
            energyError = abs(initial.getPotentialEnergy()/copies-refEnergy);
            require(initial.getForces().size() == positions.size(), "Incomplete initial forces");
            for (size_t i = 0; i < positions.size(); i++)
                for (int j = 0; j < 3; j++) {
                    size_t offset = (layout == "Mixed" && i >= positions.size()/2 ? beads : 0);
                    double delta = abs(initial.getForces()[i][j]-refForces[offset+i%beads][j]);
                    require(isfinite(delta), "Nonfinite tiled force");
                    forceError = max(forceError, delta);
                }
            // CPU evaluates the pair term in single precision on the larger box.
            double energyLimit = threads ? 0.01 : (kernel == "CpuVector" ? 0.005 : 1e-6);
            double forceLimit = threads ? 0.1 : (kernel == "CpuVector" ? 0.005 : 1e-5);
            require(energyError <= energyLimit && forceError <= forceLimit,
                    "Tiled system mismatch, energy per tile error "+to_string(energyError)+", force error "+to_string(forceError));
        }
    }
    if (rank == 0)
        cout << "platform,kernel,tiles,particles,ranks,threads,drift,warmup,steps,repeat,rank,initialEnergyErrorPerTile,initialForceError,"
             << "finalEnergyPerTile,wall_s,owned,ghosts,bondGhosts,candidates,builds,bondBuilds,pairs,migrants,ghostBytes,reverseBytes,calls,"
             << "nonbonded_s,bonded_s,neighbors_s,routes_s,ghost_s,reverse_s,integrate_s,migrate_s,"
             << "mpiControl_s,mpiRoutes_s,mpiGhost_s,mpiReverse_s,mpiMigrate_s,repairs,searchedRows,referenceBytes,"
             << "minWorkerPairs,maxWorkerPairs,peakWorkerForceBytes,activeGhosts,haloPeers,haloIdBytes,haloMaskBytes,"
             << "snapshotExtraBytes,haloMessages,migrationWindows,overlapHalo,haloRefreshes,overlapSteps,"
             << "earlyCandidates,earlyPairs,haloWait_s,layout,loadBalance,balanceInterval,balanceChecks,rebalances,"
             << "balanceMigrants,balance_s,balanceMigration_s,firstImbalance,firstPrediction,finalPairs,cutLeft,cutRight,"
             << "balanceInputBytes" << endl;
    for (int repeat = 0; repeat < repeats; repeat++) {
        context.setTime(0);
        context.setStepCount(0);
        context.setPositions(positions);
        context.setVelocities(velocities);
        verlet.step(warmup);
        int builds = 0, bondBuilds = 0, repairs = 0;
        size_t searchedRows = 0;
        if (!threads) {
            const auto& d = mpi.getPairDiagnostics(context);
            builds = d.builds;
            bondBuilds = d.bondBuilds;
            repairs = d.repairs;
            searchedRows = d.searchedRows;
            mpi.startProfiling(context);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        double start = MPI_Wtime();
        verlet.step(steps);
        double wall = MPI_Wtime()-start;
        vector<double> row{wall};
        MpiProfile p;
        if (!threads) {
            p = mpi.stopProfiling(context);
            const auto& d = mpi.getPairDiagnostics(context);
            row.insert(row.end(), {double(mpi.getOwnedIds(context).size()), double(d.ghosts), double(d.bondGhosts),
                       double(d.candidates), double(d.builds-builds), double(d.bondBuilds-bondBuilds), double(p.pairs),
                       double(p.migrants), double(p.ghostVectors*sizeof(Vec3)), double(p.reverseVectors*sizeof(Vec3)), double(p.calls)});
            double accounted = accumulate(p.seconds.begin(), p.seconds.end(), 0.0);
            require(p.calls > 0 && accounted <= wall+1e-7 && *min_element(p.seconds.begin(), p.seconds.end()) >= -1e-7,
                    "Inconsistent MPI phase timers");
        }
        else {
            row.push_back(system->getNumParticles());
            row.resize(12, 0);
        }
        row.insert(row.end(), p.seconds.begin(), p.seconds.end());
        if (!threads) {
            const auto& d = mpi.getPairDiagnostics(context);
            require(p.workerPairs.size() == size_t(workers) && accumulate(p.workerPairs.begin(), p.workerPairs.end(), 0ULL) == p.pairs,
                    "Incorrect worker count or pair accounting");
            auto limits = minmax_element(p.workerPairs.begin(), p.workerPairs.end());
            require(p.earlyPairs <= p.earlyCandidates && p.earlyPairs <= p.pairs && p.overlapSteps <= p.haloRefreshes &&
                    p.haloRefreshes <= steps && (overlap || !p.overlapSteps) &&
                    p.haloWait <= p.seconds[MpiProfile::MpiGhost]+1e-7, "Invalid halo overlap counters");
            row.insert(row.end(), {double(d.repairs-repairs), double(d.searchedRows-searchedRows),
                                   double(p.referenceVectors*sizeof(Vec3)), double(*limits.first), double(*limits.second),
                                   double(p.peakWorkerForceBytes), double(d.activeGhosts), double(d.haloPeers),
                                   double(p.haloIds*sizeof(int)), double(p.haloMaskBytes),
                                   double(p.snapshotExtraVectors*sizeof(Vec3)), double(p.haloMessages),
                                   double(p.migrationWindows), double(overlap), double(p.haloRefreshes), double(p.overlapSteps),
                                   double(p.earlyCandidates), double(p.earlyPairs), p.haloWait});
        }
        else
            row.insert(row.end(), 19, 0);
        double endEnergy = context.getState(State::Energy).getPotentialEnergy()/copies;
        require(isfinite(endEnergy), "Nonfinite final energy");
        if (!threads) {
            const auto& d = mpi.getPairDiagnostics(context);
            double left = d.cuts.empty() ? double(rank)/ranks : double(d.cuts[rank])/d.cuts.back();
            double right = d.cuts.empty() ? double(rank+1)/ranks : double(d.cuts[rank+1])/d.cuts.back();
            row.insert(row.end(), {double(p.balanceChecks), double(p.rebalances), double(p.balanceMigrants),
                       p.balanceSeconds, p.balanceMigrationSeconds, p.firstImbalance, p.firstPrediction,
                       accumulate(d.workerPairs.begin(), d.workerPairs.end(), 0.0), left, right, double(p.balanceInputBytes)});
        }
        else
            row.insert(row.end(), 11, 0);
        vector<double> rows(row.size()*ranks);
        MPI_Gather(row.data(), int(row.size()), MPI_DOUBLE, rows.data(), int(row.size()), MPI_DOUBLE, 0, MPI_COMM_WORLD);
        if (rank == 0)
            for (int r = 0; r < ranks; r++) {
                cout << setprecision(15) << platform.getName() << "," << kernel << "," << side << "," << system->getNumParticles()
                     << "," << ranks << "," << workers << "," << drift << "," << warmup << "," << steps
                     << "," << repeat << "," << r << "," << energyError << "," << forceError << "," << endEnergy;
                for (size_t i = 0; i < row.size(); i++) {
                    if (i == row.size()-11)
                        cout << "," << layout << "," << balance << "," << interval;
                    cout << "," << rows[r*row.size()+i];
                }
                cout << endl;
            }
    }
}
}

int main(int argc, char** argv) {
    int provided, rank, size;
    MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    try {
        run(argc, argv, rank, size);
    }
    catch (const exception& e) {
        cerr << "Rank " << rank << ": " << e.what() << endl;
        MPI_Abort(MPI_COMM_WORLD, 1);
        return 1;
    }
    MPI_Finalize();
    return 0;
}
