#ifndef OPENMM_MPILOADBALANCE_H_
#define OPENMM_MPILOADBALANCE_H_

#include <string>
#include <vector>

namespace OpenMM {

struct MpiCpuData;

// The grid is independent of the cutoff grid. Only whole x bins change
// owners. Cuts are replicated, particle coordinates always stay local.
class MpiLoadBalance {
public:
    static constexpr int binsPerRank = 128;
    static int parseInterval(const std::string& value);
    void initialize(MpiCpuData& data, const std::string& mode, int interval);
    void reset(MpiCpuData& data);
    void beginForce(const MpiCpuData& data, bool nonbonded);
    bool update(MpiCpuData& data, double dt);
    int slab(double fraction) const;
    double boundary(int rank) const { return double(cuts[rank])/cuts.back(); }
    bool active() const { return !cuts.empty(); }
    std::string mode = "Off", intervalText = "100";
    bool sampling = false;
    std::vector<std::vector<unsigned long long>> work;

private:
    bool costAware = false, sampleList = false;
    int interval = 100, age = 0;
    std::vector<int> cuts;
};
}
#endif
