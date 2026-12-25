#include "MpiCpuPlatform.h"
#include "openmm/Context.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/kernels.h"
#include <algorithm>
#include <cmath>
#include <typeinfo>

using namespace OpenMM;
using namespace std;

extern "C" void registerPlatforms() {
    Platform::registerPlatform(new MpiCpuPlatform());
}

MpiCpuPlatform::MpiCpuPlatform() {
    KernelFactory* factory = createMpiCpuKernelFactory();
    registerKernelFactory(CalcForcesAndEnergyKernel::Name(), factory);
    registerKernelFactory(UpdateStateDataKernel::Name(), factory);
    registerKernelFactory(ApplyConstraintsKernel::Name(), factory);
    registerKernelFactory(VirtualSitesKernel::Name(), factory);
    registerKernelFactory(MinimizeKernel::Name(), factory);
    registerKernelFactory(IntegrateVerletStepKernel::Name(), factory);
}

const string& MpiCpuPlatform::getName() const {
    static const string name = "MpiCpu";
    return name;
}

namespace {
// Keep the version and supported features together.  The enum order gives a
// deterministic error on all ranks even when several inputs are invalid.
enum Issue { OK, Empty, Force, Constraint, VirtualSite, Mass, Box, Properties, IntegratorType, Step, Bound };
constexpr int compatibilityVersion = 1;
const char* issueMessages[] = {"", "empty System", "no Force classes are supported", "constraints are unsupported",
    "virtual sites are unsupported", "masses must be finite and positive", "expected a fixed orthorhombic box",
    "platform properties are unsupported", "expected VerletIntegrator", "expected a finite positive step size",
    "integrator already bound to a different Context"};

Issue checkLocal(const System& system, const Integrator& integrator, const Vec3* box, bool properties, bool bound) {
    if (bound)
        return Bound;
    if (properties)
        return Properties;
    if (typeid(integrator) != typeid(VerletIntegrator))
        return IntegratorType;
    if (!isfinite(integrator.getStepSize()) || integrator.getStepSize() <= 0)
        return Step;
    if (system.getNumParticles() == 0)
        return Empty;
    if (system.getNumForces() != 0)
        return Force;
    if (system.getNumConstraints() != 0)
        return Constraint;
    for (int i = 0; i < system.getNumParticles(); i++) {
        if (system.isVirtualSite(i))
            return VirtualSite;
        if (!isfinite(system.getParticleMass(i)) || system.getParticleMass(i) <= 0)
            return Mass;
    }
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++)
            if (!isfinite(box[i][j]) || (i == j ? box[i][j] <= 0 : box[i][j] != 0))
                return Box;
    return OK;
}
}

void MpiCpuPlatform::contextPreflight(const System& system, const Integrator& integrator,
                                      const map<string, string>& properties, bool integratorInUse) const {
    int initialized, finalized;
    MPI_Initialized(&initialized);
    MPI_Finalized(&finalized);
    if (!initialized || finalized)
        throw OpenMMException("MpiCpu requires an active MPI runtime");
    int mainThread, provided;
    MPI_Query_thread(&provided);
    MPI_Is_thread_main(&mainThread);
    if (!mainThread || provided < MPI_THREAD_FUNNELED)
        throw OpenMMException("MpiCpu requires MPI_THREAD_FUNNELED on the MPI initialization thread");

    Vec3 box[3];
    system.getDefaultPeriodicBoxVectors(box[0], box[1], box[2]);
    int local[] = {checkLocal(system, integrator, box, !properties.empty(), integratorInUse),
                   compatibilityVersion, -compatibilityVersion, system.getNumParticles(), -system.getNumParticles()};
    int agreed[5];
    MPI_Allreduce(local, agreed, 5, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (agreed[1] != -agreed[2])
        throw OpenMMException("MpiCpu compatibility versions differ across ranks");
    if (agreed[0] != OK)
        throw OpenMMException(string("MpiCpu preflight failed: ")+issueMessages[agreed[0]]);
    if (agreed[3] != -agreed[4])
        throw OpenMMException("MpiCpu particle counts differ across ranks");

    // Compare all supported inputs exactly with bounded scratch space.  Finish
    // the same broadcasts everywhere before reporting any discrepancy.
    double settings[] = {box[0][0], box[1][1], box[2][2], integrator.getStepSize(),
                         integrator.getConstraintTolerance(), double(integrator.getIntegrationForceGroups())};
    double reference[1024];
    copy(settings, settings+6, reference);
    MPI_Bcast(reference, 6, MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int mismatch = !equal(settings, settings+6, reference);
    for (int start = 0; start < agreed[3]; ) {
        int n = min(1024, agreed[3]-start);
        for (int i = 0; i < n; i++)
            reference[i] = system.getParticleMass(start+i);
        MPI_Bcast(reference, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);
        for (int i = 0; i < n; i++)
            if (system.getParticleMass(start+i) != reference[i])
                mismatch = 1;
        start += n;
    }
    MPI_Allreduce(MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (mismatch)
        throw OpenMMException("MpiCpu System or integrator settings differ across ranks");
}

void MpiCpuPlatform::contextCreated(ContextImpl& context, const map<string, string>& properties) const {
    context.setPlatformData(new MpiCpuData(context.getSystem()));
}

void MpiCpuPlatform::contextDestroyed(ContextImpl& context) const {
    delete static_cast<MpiCpuData*>(context.getPlatformData());
}

const MpiCpuData& MpiCpuPlatform::getData(const Context& context) const {
    if (&context.getPlatform() != this)
        throw OpenMMException("Expected a Context on this MpiCpu platform");
    return *static_cast<const MpiCpuData*>(getContextImpl(context).getPlatformData());
}

bool MpiCpuPlatform::isOutputRank(const Context& context) const {
    return getData(context).rank == 0;
}

vector<int> MpiCpuPlatform::getOwnedIds(const Context& context) const {
    vector<int> ids;
    for (const auto& particle : getData(context).owned)
        ids.push_back(particle.id);
    return ids;
}

size_t MpiCpuPlatform::getParticleStorageBytes(const Context& context) const {
    return getData(context).owned.capacity()*sizeof(MpiCpuData::Particle);
}
