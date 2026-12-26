#ifndef OPENMM_MPICPUPLATFORM_H_
#define OPENMM_MPICPUPLATFORM_H_

#include "openmm/internal/DistributedPlatform.h"
#include "MpiProfile.h"
#include "MpiLoadBalance.h"
#include "openmm/Vec3.h"
#include <array>
#include <memory>
#include <mpi.h>

namespace OpenMM {

struct MpiCpuData;
class MpiNeighborList;
class MpiBonded;
class ThreadPool;

struct MpiPairDiagnostics {
    int ghosts = 0, builds = 0, repairs = 0;
    int activeGhosts = 0, haloPeers = 0;
    int balanceChecks = 0, rebalances = 0;
    double imbalanceBefore = 1, imbalanceAfter = 1;
    std::vector<int> cuts;
    size_t searchedRows = 0;
    size_t candidates = 0;
    // Counts for the last force request, summed over selected pair terms.
    std::vector<size_t> workerPairs;
    // Force index, lower global ID, higher global ID. Only collected on request.
    std::vector<std::array<int, 3>> evaluated;
    // Force index and topology index distinguish repeated bonds and angles.
    std::vector<std::array<int, 2>> evaluatedBonds, evaluatedAngles;
    int bondGhosts = 0, bondBuilds = 0;
    size_t bondOwnerBytes = 0, bondOwnerUpdates = 0;
};

class MpiCpuPlatform final : public DistributedPlatform {
public:
    MpiCpuPlatform();
    const std::string& getName() const override;
    double getSpeed() const override { return 0; }
    bool supportsDoublePrecision() const override { return true; }
    void contextPreflight(const System& system, const Integrator& integrator,
                          const std::map<std::string, std::string>& properties, bool integratorInUse) const override;
    void contextCreated(ContextImpl& context, const std::map<std::string, std::string>& properties) const override;
    void contextDestroyed(ContextImpl& context) const override;
    bool isOutputRank(const Context& context) const override;

    // Local diagnostics for the ownership and memory tests.
    std::vector<int> getOwnedIds(const Context& context) const;
    size_t getParticleStorageBytes(const Context& context) const;
    void recordPairs(Context& context, bool enable) const;
    const MpiPairDiagnostics& getPairDiagnostics(const Context& context) const;
    void startProfiling(Context& context) const;
    MpiProfile stopProfiling(Context& context) const;
    const std::string& getPropertyValue(const Context& context, const std::string& property) const override;
private:
    const MpiCpuData& getData(const Context& context) const;
};

struct MpiCpuData {
    struct Particle {
        int id;
        Vec3 position, velocity;
    };
    MpiCpuData(const System& system, const std::string& cellScale, int numThreads);
    static double parseCellScale(const std::string& value);
    ~MpiCpuData();
    MpiCpuData(const MpiCpuData&) = delete;
    MpiCpuData& operator=(const MpiCpuData&) = delete;

    void setField(const std::vector<Vec3>& values, Vec3 Particle::*field);
    void getField(std::vector<Vec3>& values, Vec3 Particle::*field) const;
    void gather(std::vector<Vec3>& values, const std::vector<Vec3>& local) const;
    void migrate();
    int owner(double x) const;
    bool hasForces() const { return neighbors || bonded; }

    MPI_Comm comm;
    MPI_Datatype vecType, particleType;
    int rank, size, count;
    Vec3 box[3];
    double time = 0;
    double potential = 0;
    long long step = 0;
    std::vector<Particle> owned;
    std::vector<Vec3> forces;
    std::unique_ptr<MpiNeighborList> neighbors;
    std::unique_ptr<MpiBonded> bonded;
    unsigned int neighborGroups = 0, bondedGroups = 0;
    std::string cellScale;
    const std::string threads;
    std::unique_ptr<ThreadPool> pool;
    // Reuse one owned + ghost force array per worker across pair terms.
    std::vector<std::vector<Vec3>> workerForces;
    bool clearWorkerForces = false, workerFailed = false;
    MpiPairDiagnostics diagnostics;
    MpiLoadBalance balance;
    MpiProfile profile;
    bool recordPairs = false, useCpuVector = false;
    bool overlapHalo = false;
};

KernelFactory* createMpiCpuKernelFactory();

} // namespace OpenMM

#endif
