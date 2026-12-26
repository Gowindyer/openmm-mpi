#ifndef OPENMM_MPIPROFILE_H_
#define OPENMM_MPIPROFILE_H_

#include <array>
#include <cstdint>
#include <vector>
#include <mpi.h>

namespace OpenMM {

// Rank-local Verlet counters.  No clock reads, synchronization or pair
// traces are needed when profiling is disabled.
struct MpiProfile {
    enum Phase {
        Nonbonded, Bonded, Neighbors, Routes, Ghost, Reverse, Integrate, Migrate,
        MpiControl, MpiRoutes, MpiGhost, MpiReverse, MpiMigrate, Count
    };
    std::array<double, Count> seconds{};
    std::uint64_t pairs = 0, ghostVectors = 0, reverseVectors = 0, migrants = 0, calls = 0;
    std::uint64_t referenceVectors = 0;
    std::uint64_t haloIds = 0, haloMaskBytes = 0, snapshotExtraVectors = 0;
    std::uint64_t haloMessages = 0, migrationWindows = 0;
    // Subsets of existing counters and timers, never added to phase totals.
    std::uint64_t haloRefreshes = 0, overlapSteps = 0, earlyCandidates = 0, earlyPairs = 0;
    double haloWait = 0;
    double balanceSeconds = 0, balanceMigrationSeconds = 0;
    std::uint64_t balanceChecks = 0, rebalances = 0, balanceMigrants = 0;
    std::uint64_t balanceInputBytes = 0;
    double firstImbalance = 0, firstPrediction = 0;
    std::vector<std::uint64_t> workerPairs;
    std::uint64_t peakWorkerForceBytes = 0;
    bool enabled = false;

    // Exclude nested phases (especially blocking MPI calls) from the
    // enclosing phase.  A timer never spans a getState or output gather.
    class Timer {
    public:
        Timer(MpiProfile& profile, Phase phase) : profile(profile), parent(profile.active) {
            if (profile.enabled) {
                profile.active = phase;
                start = MPI_Wtime();
            }
        }
        ~Timer() {
            if (profile.enabled) {
                double duration = MPI_Wtime()-start;
                profile.seconds[profile.active] += duration;
                if (parent != Count)
                    profile.seconds[parent] -= duration;
                profile.active = parent;
            }
        }
        Timer(const Timer&) = delete;
        Timer& operator=(const Timer&) = delete;
    private:
        MpiProfile& profile;
        Phase parent;
        double start;
    };

    template<class Function, class... Args>
    void call(Phase phase, Function function, Args... args) {
        Timer timer(*this, phase);
        if (enabled)
            calls++;
        function(args...);
    }
private:
    Phase active = Count;
};

} // namespace OpenMM

#endif
