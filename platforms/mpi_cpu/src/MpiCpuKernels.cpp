#include "MpiCpuPlatform.h"
#include "openmm/KernelFactory.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/kernels.h"
#include <cmath>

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
    void computeShiftedVelocities(ContextImpl& context, double, vector<Vec3>& v) override {
        getVelocities(context, v);
    }
    void getForces(ContextImpl&, vector<Vec3>& forces) override {
        forces.assign(data.rank == 0 ? data.count : 0, Vec3());
    }
    void getEnergyParameterDerivatives(ContextImpl&, map<string, double>& derivs) override {
        derivs.clear();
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
        double dt = integrator.getStepSize();
        // The integrator's step size is mutable after construction.  Agree on
        // it before any rank advances its particles or enters migration.
        if (!isfinite(dt) || dt <= 0)
            dt = 0;
        double limits[] = {dt, -dt};
        MPI_Allreduce(MPI_IN_PLACE, limits, 2, MPI_DOUBLE, MPI_MIN, data.comm);
        if (limits[0] == 0 || limits[0] != -limits[1])
            throw OpenMMException("MpiCpu requires the same finite positive step size on every rank");
        int invalid = 0;
        for (auto& p : data.owned) {
            Vec3 next = p.position + p.velocity*dt;
            // Match the CPU leapfrog convention after the position update.
            p.velocity = (next-p.position)*(1/dt);
            p.position = next;
            for (int j = 0; j < 3; j++)
                if (!isfinite(next[j]) || !isfinite(p.velocity[j]))
                    invalid = 1;
        }
        MPI_Allreduce(MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, data.comm);
        if (invalid)
            throw OpenMMException("Nonfinite MpiCpu particle state");
        data.migrate();
        data.time += dt;
        data.step++;
    }
    double computeKineticEnergy(ContextImpl& context, const VerletIntegrator&) override {
        auto& data = dataFor(context);
        double energy = 0;
        for (const auto& p : data.owned)
            energy += 0.5*context.getSystem().getParticleMass(p.id)*p.velocity.dot(p.velocity);
        MPI_Allreduce(MPI_IN_PLACE, &energy, 1, MPI_DOUBLE, MPI_SUM, data.comm);
        return energy;
    }
};

// These operations are empty only because preflight rejects every Force,
// constraint and virtual site before kernel selection.
class ForceKernel final : public CalcForcesAndEnergyKernel {
public:
    using CalcForcesAndEnergyKernel::CalcForcesAndEnergyKernel;
    void initialize(const System&) override {}
    void beginComputation(ContextImpl&, bool, bool, int) override {}
    double finishComputation(ContextImpl&, bool, bool, int, bool&) override { return 0; }
};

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
