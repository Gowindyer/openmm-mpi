#ifndef OPENMM_MPICPUPLATFORM_H_
#define OPENMM_MPICPUPLATFORM_H_

#include "openmm/internal/DistributedPlatform.h"
#include "openmm/Vec3.h"
#include <mpi.h>

namespace OpenMM {

struct MpiCpuData;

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
private:
    const MpiCpuData& getData(const Context& context) const;
};

struct MpiCpuData {
    struct Particle {
        int id;
        Vec3 position, velocity;
    };
    explicit MpiCpuData(const System& system);
    ~MpiCpuData();
    MpiCpuData(const MpiCpuData&) = delete;
    MpiCpuData& operator=(const MpiCpuData&) = delete;

    void setField(const std::vector<Vec3>& values, Vec3 Particle::*field);
    void getField(std::vector<Vec3>& values, Vec3 Particle::*field) const;
    void migrate();
    int owner(double x) const;

    MPI_Comm comm;
    MPI_Datatype vecType, particleType;
    int rank, size, count;
    Vec3 box[3];
    double time = 0;
    long long step = 0;
    std::vector<Particle> owned;
};

KernelFactory* createMpiCpuKernelFactory();

} // namespace OpenMM

#endif
