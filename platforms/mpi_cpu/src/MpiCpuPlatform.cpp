#include "MpiCpuPlatform.h"
#include "MpiCustomNonbonded.h"
#include "openmm/Context.h"
#include "openmm/OpenMMException.h"
#include "openmm/System.h"
#include "openmm/VerletIntegrator.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/hardware.h"
#include "openmm/kernels.h"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <memory>
#include <typeinfo>

using namespace OpenMM;
using namespace std;

extern "C" void registerPlatforms() {
    Platform::registerPlatform(new MpiCpuPlatform());
}

MpiCpuPlatform::MpiCpuPlatform() {
    platformProperties.push_back("CellScale");
    setPropertyDefaultValue("CellScale", "1");
    platformProperties.push_back("NonbondedKernel");
    setPropertyDefaultValue("NonbondedKernel", "Scalar");
    platformProperties.push_back("Threads");
    setPropertyDefaultValue("Threads", "1");
    platformProperties.push_back("OverlapHalo");
    setPropertyDefaultValue("OverlapHalo", "false");
    platformProperties.push_back("LoadBalance");
    setPropertyDefaultValue("LoadBalance", "Off");
    platformProperties.push_back("BalanceInterval");
    setPropertyDefaultValue("BalanceInterval", "100");
    KernelFactory* factory = createMpiCpuKernelFactory();
    registerKernelFactory(CalcForcesAndEnergyKernel::Name(), factory);
    registerKernelFactory(UpdateStateDataKernel::Name(), factory);
    registerKernelFactory(ApplyConstraintsKernel::Name(), factory);
    registerKernelFactory(VirtualSitesKernel::Name(), factory);
    registerKernelFactory(MinimizeKernel::Name(), factory);
    registerKernelFactory(IntegrateVerletStepKernel::Name(), factory);
    registerKernelFactory(CalcCustomNonbondedForceKernel::Name(), factory);
    registerKernelFactory(CalcHarmonicBondForceKernel::Name(), factory);
    registerKernelFactory(CalcHarmonicAngleForceKernel::Name(), factory);
}

const string& MpiCpuPlatform::getName() const {
    static const string name = "MpiCpu";
    return name;
}

namespace {
// Keep the version and supported features together.  The enum order gives a
// deterministic error on all ranks even when several inputs are invalid.
enum Issue { OK, Empty, Constraint, VirtualSite, Mass, Box, Properties, IntegratorType, Step, Bound };
constexpr int compatibilityVersion = 12;

int parseThreads(const string& value) {
    int n = 0;
    auto end = value.data()+value.size();
    auto result = from_chars(value.data(), end, n);
    if (result.ec != errc() || result.ptr != end || n < 1 || n > getNumProcessors())
        return 0;
    return n;
}
const char* issueMessages[] = {"", "empty System", "constraints are unsupported",
    "virtual sites are unsupported", "masses must be finite and positive", "expected a fixed orthorhombic box",
    "invalid platform properties (CellScale must be 0.5, 1 or 2, NonbondedKernel must be Scalar or CpuVector, "
    "OverlapHalo must be true or false, Threads must be a positive integer up to the host logical processor count, "
    "LoadBalance must be Off, Particles, PairWork or CommunicationAware and BalanceInterval must be a positive integer)",
    "expected VerletIntegrator", "expected a finite positive step size",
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
    string scale = properties.count("CellScale") ? properties.at("CellScale") : getPropertyDefaultValue("CellScale");
    string kernel = properties.count("NonbondedKernel") ? properties.at("NonbondedKernel") : getPropertyDefaultValue("NonbondedKernel");
    int threads = parseThreads(properties.count("Threads") ? properties.at("Threads") : getPropertyDefaultValue("Threads"));
    string overlap = properties.count("OverlapHalo") ? properties.at("OverlapHalo") : getPropertyDefaultValue("OverlapHalo");
    string balance = properties.count("LoadBalance") ? properties.at("LoadBalance") : getPropertyDefaultValue("LoadBalance");
    int interval = MpiLoadBalance::parseInterval(properties.count("BalanceInterval") ?
                   properties.at("BalanceInterval") : getPropertyDefaultValue("BalanceInterval"));
    size_t known = properties.count("CellScale")+properties.count("NonbondedKernel")+properties.count("Threads")+
                   properties.count("OverlapHalo")+properties.count("LoadBalance")+properties.count("BalanceInterval");
    bool invalid = threads == 0 || properties.size() != known || (overlap != "true" && overlap != "false") ||
                   interval == 0 || (balance != "Off" && balance != "Particles" && balance != "PairWork" &&
                                     balance != "CommunicationAware") ||
                   MpiCpuData::parseCellScale(scale) == 0 || (kernel != "Scalar" && kernel != "CpuVector");
    int local[] = {checkLocal(system, integrator, box, invalid, integratorInUse),
                   compatibilityVersion, -compatibilityVersion, system.getNumParticles(), -system.getNumParticles()};
    array<unsigned char, 20> fingerprint{};
    string forceError;
    try {
        fingerprint = validateMpiForces(system, box, kernel == "CpuVector");
    }
    catch (const exception& error) {
        forceError = error.what();
    }
    int agreed[5];
    MPI_Allreduce(local, agreed, 5, MPI_INT, MPI_MAX, MPI_COMM_WORLD);
    if (agreed[1] != -agreed[2])
        throw OpenMMException("MpiCpu compatibility versions differ across ranks");
    if (agreed[0] != OK)
        throw OpenMMException(string("MpiCpu preflight failed: ")+issueMessages[agreed[0]]);
    if (agreed[3] != -agreed[4])
        throw OpenMMException("MpiCpu particle counts differ across ranks");
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    int failed = forceError.empty() ? size : rank;
    MPI_Allreduce(MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MIN, MPI_COMM_WORLD);
    if (failed != size) {
        int length = (int) forceError.size();
        MPI_Bcast(&length, 1, MPI_INT, failed, MPI_COMM_WORLD);
        forceError.resize(length);
        MPI_Bcast(forceError.data(), length, MPI_CHAR, failed, MPI_COMM_WORLD);
        throw OpenMMException("MpiCpu preflight failed: "+forceError);
    }
    auto referenceFingerprint = fingerprint;
    MPI_Bcast(referenceFingerprint.data(), (int) fingerprint.size(), MPI_UNSIGNED_CHAR, 0, MPI_COMM_WORLD);

    // Compare the remaining inputs exactly with bounded scratch space.  Finish
    // the same broadcasts everywhere before reporting any discrepancy.
    double settings[] = {box[0][0], box[1][1], box[2][2], integrator.getStepSize(),
                         integrator.getConstraintTolerance(), double(integrator.getIntegrationForceGroups()),
                         MpiCpuData::parseCellScale(scale), double(kernel == "CpuVector"), double(threads), double(overlap == "true"),
                         double(balance == "Particles"), double(balance == "PairWork"),
                         double(balance == "CommunicationAware"), double(interval)};
    double reference[1024];
    copy(begin(settings), end(settings), reference);
    MPI_Bcast(reference, (int) std::size(settings), MPI_DOUBLE, 0, MPI_COMM_WORLD);
    int mismatch = fingerprint != referenceFingerprint || !equal(begin(settings), end(settings), reference);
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
    string kernel = properties.count("NonbondedKernel") ? properties.at("NonbondedKernel") : getPropertyDefaultValue("NonbondedKernel");
    int threads = parseThreads(properties.count("Threads") ? properties.at("Threads") : getPropertyDefaultValue("Threads"));
    auto data = make_unique<MpiCpuData>(context.getSystem(), properties.count("CellScale") ?
                                properties.at("CellScale") : getPropertyDefaultValue("CellScale"), threads);
    data->useCpuVector = kernel == "CpuVector";
    data->balance.initialize(*data, properties.count("LoadBalance") ? properties.at("LoadBalance") : getPropertyDefaultValue("LoadBalance"),
                             MpiLoadBalance::parseInterval(properties.count("BalanceInterval") ?
                             properties.at("BalanceInterval") : getPropertyDefaultValue("BalanceInterval")));
    data->overlapHalo = (properties.count("OverlapHalo") ? properties.at("OverlapHalo") : getPropertyDefaultValue("OverlapHalo")) == "true";
    context.setPlatformData(data.release());
}

const string& MpiCpuPlatform::getPropertyValue(const Context& context, const string& property) const {
    if (property == "LoadBalance")
        return getData(context).balance.mode;
    if (property == "BalanceInterval")
        return getData(context).balance.intervalText;
    if (property == "CellScale")
        return getData(context).cellScale;
    if (property == "Threads")
        return getData(context).threads;
    if (property == "OverlapHalo") {
        static const string yes = "true", no = "false";
        return getData(context).overlapHalo ? yes : no;
    }
    if (property == "NonbondedKernel") {
        static const string scalar = "Scalar", vector = "CpuVector";
        return getData(context).useCpuVector ? vector : scalar;
    }
    return Platform::getPropertyValue(context, property);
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
    const auto& data = getData(context);
    return data.owned.capacity()*sizeof(MpiCpuData::Particle)+data.forces.capacity()*sizeof(Vec3);
}

void MpiCpuPlatform::recordPairs(Context& context, bool enable) const {
    getData(context); // Check the platform before accessing mutable data.
    auto& data = *static_cast<MpiCpuData*>(getContextImpl(context).getPlatformData());
    data.recordPairs = enable;
    vector<array<int, 3>>().swap(data.diagnostics.evaluated);
    vector<array<int, 2>>().swap(data.diagnostics.evaluatedBonds);
    vector<array<int, 2>>().swap(data.diagnostics.evaluatedAngles);
}

const MpiPairDiagnostics& MpiCpuPlatform::getPairDiagnostics(const Context& context) const {
    return getData(context).diagnostics;
}

void MpiCpuPlatform::startProfiling(Context& context) const {
    getData(context);
    auto& data = *static_cast<MpiCpuData*>(getContextImpl(context).getPlatformData());
    data.profile = MpiProfile();
    data.profile.workerPairs.resize(data.diagnostics.workerPairs.size());
    data.profile.enabled = true;
}

MpiProfile MpiCpuPlatform::stopProfiling(Context& context) const {
    getData(context);
    auto& data = *static_cast<MpiCpuData*>(getContextImpl(context).getPlatformData());
    data.profile.enabled = false;
    return data.profile;
}
