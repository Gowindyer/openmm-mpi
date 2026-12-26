#include "MpiCpuPlatform.h"
#include "MpiBonded.h"
#include "MpiCustomNonbonded.h"
#include "MpiNeighborList.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/kernels.h"
#include <algorithm>
#include <cmath>
#include <limits>

using namespace OpenMM;
using namespace std;

namespace {
MpiCpuData& dataFor(ContextImpl& context) {
    return *static_cast<MpiCpuData*>(context.getPlatformData());
}

class StateKernel final : public UpdateStateDataKernel {
public:
    StateKernel(const Platform& platform, ContextImpl& context) :
            UpdateStateDataKernel(Name(), platform), data(dataFor(context)) {}
    void initialize(const System&) override {}
    double getTime(const ContextImpl&) const override { return data.time; }
    void setTime(ContextImpl&, double time) override { data.time = time; }
    long long getStepCount(const ContextImpl&) const override { return data.step; }
    void setStepCount(const ContextImpl&, long long step) override { data.step = step; }
    void getPositions(ContextImpl&, vector<Vec3>& v, bool) override {
        data.getField(v, &MpiCpuData::Particle::position);
    }
    void setPositions(ContextImpl&, const vector<Vec3>& v) override {
        data.setField(v, &MpiCpuData::Particle::position);
    }
    void getVelocities(ContextImpl&, vector<Vec3>& v) override {
        data.getField(v, &MpiCpuData::Particle::velocity);
    }
    void setVelocities(ContextImpl&, const vector<Vec3>& v) override {
        data.setField(v, &MpiCpuData::Particle::velocity);
    }
    void computeShiftedVelocities(ContextImpl& context, double shift, vector<Vec3>& v) override {
        vector<Vec3> local(data.owned.size());
        for (size_t i = 0; i < local.size(); i++) {
            const auto& p = data.owned[i];
            local[i] = p.velocity;
            if (shift != 0 && data.hasForces())
                local[i] += data.forces[i]*(shift/context.getSystem().getParticleMass(p.id));
        }
        data.gather(v, local);
    }
    void getForces(ContextImpl&, vector<Vec3>& forces) override {
        if (data.hasForces())
            data.gather(forces, data.forces);
        else
            forces.assign(data.rank == 0 ? data.count : 0, Vec3());
    }
    void getEnergyParameterDerivatives(ContextImpl& context, map<string, double>& derivs) override {
        derivs.clear();
        // Explicit energy derivatives are rejected at construction. OpenMM
        // still reports a zero entry for each undeclared global derivative.
        for (const auto& parameter : context.getParameters())
            derivs[parameter.first] = 0;
    }
    void getPeriodicBoxVectors(ContextImpl&, Vec3& a, Vec3& b, Vec3& c) const override {
        a = data.box[0];
        b = data.box[1];
        c = data.box[2];
    }
    void setPeriodicBoxVectors(ContextImpl&, const Vec3& a, const Vec3& b, const Vec3& c) override {
        if (a != data.box[0] || b != data.box[1] || c != data.box[2])
            throw OpenMMException("MpiCpu requires a fixed box");
    }
    void createCheckpoint(ContextImpl&, ostream&) override {
        throw OpenMMException("MpiCpu does not support checkpoints");
    }
    void loadCheckpoint(ContextImpl&, istream&) override {
        throw OpenMMException("MpiCpu does not support checkpoints");
    }
private:
    MpiCpuData& data;
};

class VerletKernel final : public IntegrateVerletStepKernel {
public:
    using IntegrateVerletStepKernel::IntegrateVerletStepKernel;
    void initialize(const System&, const VerletIntegrator&) override {}
    void execute(ContextImpl& context, const VerletIntegrator& integrator) override {
        auto& data = dataFor(context);
        MpiProfile::Timer timer(data.profile, MpiProfile::Integrate);
        double dt = integrator.getStepSize();
        // The integrator's step size is mutable after construction.  Agree on
        // it before any rank advances its particles or enters migration.
        if (!isfinite(dt) || dt <= 0)
            dt = 0;
        double limits[] = {dt, -dt};
        data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, limits, 2, MPI_DOUBLE, MPI_MIN, data.comm);
        if (limits[0] == 0 || limits[0] != -limits[1])
            throw OpenMMException("MpiCpu requires the same finite positive step size on every rank");
        int invalid = 0;
        for (size_t i = 0; i < data.owned.size(); i++) {
            auto& p = data.owned[i];
            if (data.hasForces())
                p.velocity += data.forces[i]*(dt/context.getSystem().getParticleMass(p.id));
            Vec3 next = p.position + p.velocity*dt;
            // Match the CPU leapfrog convention after the position update.
            p.velocity = (next-p.position)*(1/dt);
            p.position = next;
            for (int j = 0; j < 3; j++)
                if (!isfinite(next[j]) || !isfinite(p.velocity[j]))
                    invalid = 1;
        }
        data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, data.comm);
        if (invalid)
            throw OpenMMException("Nonfinite MpiCpu particle state");
        // All reverse transfers and integration are complete. Commit new
        // cuts before the single migration to the final owner.
        bool changed = data.balance.update(data, dt);
        double start = changed && data.profile.enabled ? MPI_Wtime() : 0;
        auto migrants = data.profile.migrants;
        data.migrate();
        if (changed && data.profile.enabled) {
            data.profile.balanceMigrationSeconds += MPI_Wtime()-start;
            data.profile.balanceMigrants += data.profile.migrants-migrants;
        }
        data.time += dt;
        data.step++;
    }
    double computeKineticEnergy(ContextImpl& context, const VerletIntegrator& integrator) override {
        auto& data = dataFor(context);
        double energy = 0;
        for (size_t i = 0; i < data.owned.size(); i++) {
            const auto& p = data.owned[i];
            double mass = context.getSystem().getParticleMass(p.id);
            Vec3 v = p.velocity;
            if (data.hasForces())
                v += data.forces[i]*(0.5*integrator.getStepSize()/mass);
            energy += 0.5*mass*v.dot(v);
        }
        MPI_Allreduce(MPI_IN_PLACE, &energy, 1, MPI_DOUBLE, MPI_SUM, data.comm);
        return energy;
    }
};

class ForceKernel final : public CalcForcesAndEnergyKernel {
public:
    using CalcForcesAndEnergyKernel::CalcForcesAndEnergyKernel;
    void initialize(const System&) override {}
    void beginComputation(ContextImpl& context, bool includeForces, bool includeEnergy, int groups) override {
        auto& data = dataFor(context);
        if (!data.hasForces())
            return;
        // Agree on the request before selecting any communication paths.
        vector<double> settings = {double(groups), double(includeForces), double(includeEnergy)};
        for (const auto& param : context.getParameters())
            settings.push_back(param.second);
        auto root = settings;
        data.profile.call(MpiProfile::MpiControl, MPI_Bcast, root.data(), (int) root.size(), MPI_DOUBLE, 0, data.comm);
        int mismatch = root != settings;
        for (double v : settings)
            if (!isfinite(v) || (data.useCpuVector && abs(v) > numeric_limits<float>::max()))
                mismatch = 1;
        data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &mismatch, 1, MPI_INT, MPI_MAX, data.comm);
        if (mismatch)
            throw OpenMMException("MpiCpu force requests or global parameters differ across ranks, are nonfinite or exceed kernel range");
        data.potential = 0;
        data.balance.beginForce(data, (groups & data.neighborGroups) != 0);
        data.workerFailed = false;
        data.clearWorkerForces = includeForces;
        fill(data.diagnostics.workerPairs.begin(), data.diagnostics.workerPairs.end(), 0);
        data.diagnostics.evaluated.clear();
        data.diagnostics.evaluatedBonds.clear();
        data.diagnostics.evaluatedAngles.clear();
        if (includeForces)
            data.forces.assign(data.owned.size(), Vec3());
        if (groups & data.neighborGroups)
            data.neighbors->prepare(data, includeForces);
        if (groups & data.bondedGroups)
            data.bonded->prepare(data, includeForces);
    }
    double finishComputation(ContextImpl& context, bool includeForces, bool includeEnergy, int groups, bool&) override {
        auto& data = dataFor(context);
        if (!data.hasForces())
            return 0;
        if (data.pool && (groups & data.neighborGroups)) {
            // The normal force validity reduction below also propagates
            // worker errors. Energy-only requests need a separate check.
            if (!includeForces) {
                int failed = data.workerFailed;
                data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &failed, 1, MPI_INT, MPI_MAX, data.comm);
                if (failed)
                    throw OpenMMException("MpiCpu nonbonded worker failed");
            }
            else if (!data.workerFailed && !data.clearWorkerForces) {
                MpiProfile::Timer timer(data.profile, MpiProfile::Nonbonded);
                auto& list = *data.neighbors;
                if (data.profile.enabled) {
                    uint64_t bytes = 0;
                    for (const auto& buffer : data.workerForces)
                        bytes += buffer.capacity()*sizeof(Vec3);
                    data.profile.peakWorkerForceBytes = max(data.profile.peakWorkerForceBytes, bytes);
                }
                // Each worker reduces a disjoint interval. Add to existing
                // bonded contributions, then return ghost forces exactly once.
                data.pool->execute([&](ThreadPool& pool, int thread) {
                    size_t begin = list.getNumSlots()*thread/pool.getNumThreads();
                    size_t end = list.getNumSlots()*(thread+1)/pool.getNumThreads();
                    for (size_t i = begin; i < end; i++) {
                        Vec3 sum;
                        for (const auto& forces : data.workerForces)
                            sum += forces[i];
                        list.secondForce(data, i) += sum;
                    }
                });
                data.pool->waitForThreads();
            }
        }
        if (includeForces) {
            if (groups & data.neighborGroups)
                data.neighbors->returnForces(data);
            if (groups & data.bondedGroups)
                data.bonded->returnForces(data);
            // An undefined radial direction or a singular potential on a
            // single rank must fail collectively before any integration.
            int invalid = 0;
            for (const auto& force : data.forces)
                for (int j = 0; j < 3; j++)
                    if (!isfinite(force[j]))
                        invalid = 1;
            // Even a rank that skipped reduction on failure participated
            // in both scheduled reverse exchanges before reaching here.
            if (data.workerFailed)
                invalid = 2;
            data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, data.comm);
            if (invalid == 2)
                throw OpenMMException("MpiCpu nonbonded worker failed");
            if (invalid)
                throw OpenMMException("Nonfinite MpiCpu forces, check for overlapping particles");
        }
        if (includeEnergy)
            data.profile.call(MpiProfile::MpiControl, MPI_Allreduce, MPI_IN_PLACE, &data.potential, 1,
                              MPI_DOUBLE, MPI_SUM, data.comm);
        if (!isfinite(data.potential))
            throw OpenMMException("Nonfinite MpiCpu potential energy");
        return data.potential;
    }
};

// Preflight rejects all constraints and virtual sites.
class ConstraintsKernel final : public ApplyConstraintsKernel {
public:
    using ApplyConstraintsKernel::ApplyConstraintsKernel;
    void initialize(const System&) override {}
    void apply(ContextImpl&, double) override {}
    void applyToVelocities(ContextImpl&, double) override {}
};

class SitesKernel final : public VirtualSitesKernel {
public:
    using VirtualSitesKernel::VirtualSitesKernel;
    void initialize(const System&) override {}
    void computePositions(ContextImpl&) override {}
};

class Factory final : public KernelFactory {
public:
    KernelImpl* createKernelImpl(string name, const Platform& platform, ContextImpl& context) const override {
        if (name == StateKernel::Name())
            return new StateKernel(platform, context);
        if (name == VerletKernel::Name())
            return new VerletKernel(name, platform);
        if (name == ForceKernel::Name())
            return new ForceKernel(name, platform);
        if (name == CalcCustomNonbondedForceKernel::Name()) {
            auto& data = dataFor(context);
            return createMpiCustomNonbondedKernel(platform, data.useCpuVector, data.pool ? data.pool->getNumThreads() : 1);
        }
        if (name == CalcHarmonicBondForceKernel::Name())
            return createMpiHarmonicBondKernel(platform);
        if (name == CalcHarmonicAngleForceKernel::Name())
            return createMpiHarmonicAngleKernel(platform);
        if (name == ConstraintsKernel::Name())
            return new ConstraintsKernel(name, platform);
        if (name == SitesKernel::Name())
            return new SitesKernel(name, platform);
        // OpenMM includes Minimize in the required list but creates it lazily.
        if (name == MinimizeKernel::Name())
            throw OpenMMException("MpiCpu does not support minimization");
        throw OpenMMException("Unknown MpiCpu kernel "+name);
    }
};
}

KernelFactory* OpenMM::createMpiCpuKernelFactory() {
    return new Factory();
}
