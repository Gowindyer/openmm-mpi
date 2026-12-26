#include "MpiCustomNonbonded.h"
#include "MpiNeighborList.h"
#include "CpuCustomNonbondedVector.h"
#include "ReferenceTabulatedFunction.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/CompiledExpressionSet.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/ThreadPool.h"
#include "openmm/internal/hardware.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Operation.h"
#include "SHA1.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <mutex>
#include <unordered_set>

using namespace OpenMM;
using namespace std;

namespace {
uint64_t pairKey(int a, int b) {
    return (uint64_t(min(a, b))<<32) | uint32_t(max(a, b));
}

int mpiVectorWidth() {
    // Builds without the Lepton JIT only support four lanes, even on AVX.
    const auto& widths = Lepton::CompiledVectorExpression::getAllowedWidths();
    return getVectorWidth() == 8 && find(widths.begin(), widths.end(), 8) != widths.end() ? 8 : 4;
}

// Stream the static configuration without constructing a second global System.
// The checksum detects accidental configuration differences between ranks.
struct ForceFingerprint {
    CSHA1 hash;
    template<class T> void add(T value) {
        hash.Update(reinterpret_cast<const unsigned char*>(&value), sizeof(T));
    }
    void add(const string& value) {
        add(value.size());
        hash.Update(reinterpret_cast<const unsigned char*>(value.data()), value.size());
    }
};

// Preflight and kernel initialization must resolve custom function names
// identically. Lepton clones the wrappers, which share the Reference
// adapter's snapshot of the values for the lifetime of the expression.
Lepton::ParsedExpression parseEnergy(const CustomNonbondedForce& force, bool useCpuVector, ForceFingerprint* fingerprint = nullptr) {
    map<string, Lepton::CustomFunction*> functions;
    vector<unique_ptr<Lepton::CustomFunction>> adapters;
    adapters.reserve(force.getNumTabulatedFunctions());
    if (fingerprint)
        fingerprint->add(force.getNumTabulatedFunctions());
    for (int i = 0; i < force.getNumTabulatedFunctions(); i++) {
        const string& name = force.getTabulatedFunctionName(i);
        const auto& table = force.getTabulatedFunction(i);
        if (name.empty() || functions.count(name))
            throw OpenMMException("Empty or duplicate tabulated function name: "+name);
        if (typeid(table) != typeid(Discrete2DFunction))
            throw OpenMMException("MpiCpu supports only Discrete2DFunction tables: "+name);
        if (fingerprint) {
            int nx, ny;
            vector<double> values;
            static_cast<const Discrete2DFunction&>(table).getFunctionParameters(nx, ny, values);
            if (nx <= 0 || ny <= 0 || nx > numeric_limits<int>::max()/ny || values.size() != size_t(nx)*ny)
                throw OpenMMException("Invalid Discrete2DFunction dimensions: "+name);
            fingerprint->add(name);
            fingerprint->add(string("Discrete2DFunction"));
            fingerprint->add(nx);
            fingerprint->add(ny);
            for (double value : values) {
                if (!isfinite(value))
                    throw OpenMMException("Nonfinite Discrete2DFunction value: "+name);
                if (useCpuVector && abs(value) > numeric_limits<float>::max())
                    throw OpenMMException("Discrete2DFunction value exceeds CpuVector range: "+name);
                fingerprint->add(value);
            }
        }
        adapters.emplace_back(createReferenceTabulatedFunction(table));
        functions.emplace(name, adapters.back().get());
    }
    return Lepton::Parser::parse(force.getEnergyFunction(), functions).optimize();
}

void checkVariables(const Lepton::ExpressionTreeNode& node, const set<string>& variables) {
    const auto& op = node.getOperation();
    if (op.getId() == Lepton::Operation::VARIABLE && !variables.count(op.getName()))
        throw OpenMMException("Unknown CustomNonbondedForce variable "+op.getName());
    for (const auto& child : node.getChildren())
        checkVariables(child, variables);
}

// Lepton expressions contain mutable variable bindings and workspaces.
// Create them at stable addresses on the controlling thread before use.
struct Worker {
    Lepton::CompiledExpression energy, derivative;
    CompiledExpressionSet expressions;
    int distanceIndex;
    vector<pair<int, int>> parameterIndices;
    vector<pair<string, int>> globals;
    unique_ptr<CpuCustomNonbondedVector> batch;
    vector<array<int, 3>> trace;
    double potential;
    size_t evaluated, earlyPairs;
    unsigned long long* hits = nullptr;
    bool failed;
};

class CustomKernel final : public CalcCustomNonbondedForceKernel {
public:
    CustomKernel(const Platform& platform, bool useCpuVector, int threads) :
            CalcCustomNonbondedForceKernel(Name(), platform), useCpuVector(useCpuVector), workers(threads) {}
    void initialize(const System& system, const CustomNonbondedForce& force) override {
        for (index = 0; index < system.getNumForces(); index++)
            if (&system.getForce(index) == &force)
                break;
        cutoff = force.getCutoffDistance();
        auto parsed = parseEnergy(force, useCpuVector);
        auto radial = parsed.differentiate("r");
        vector<string> names;
        for (int i = 0; i < force.getNumPerParticleParameters(); i++)
            names.push_back(force.getPerParticleParameterName(i));
        for (auto& worker : workers) {
            if (useCpuVector) {
                int width = mpiVectorWidth();
                worker.batch = make_unique<CpuCustomNonbondedVector>(parsed.createCompiledVectorExpression(width),
                        radial.createCompiledVectorExpression(width), names, vector<string>());
            }
            else {
                worker.energy = parsed.createCompiledExpression();
                worker.derivative = radial.createCompiledExpression();
                auto& expressions = worker.expressions;
                expressions.registerExpression(worker.energy);
                expressions.registerExpression(worker.derivative);
                worker.distanceIndex = expressions.getVariableIndex("r");
                for (const auto& name : names)
                    worker.parameterIndices.emplace_back(expressions.getVariableIndex(name+"1"), expressions.getVariableIndex(name+"2"));
            }
            for (int i = 0; i < force.getNumGlobalParameters(); i++) {
                auto name = force.getGlobalParameterName(i);
                worker.globals.emplace_back(name, useCpuVector ? -1 : worker.expressions.getVariableIndex(name));
            }
        }
        vector<double> values;
        numParams = names.size();
        if (useCpuVector)
            vectorParameters.reserve(numParams*force.getNumParticles());
        else
            parameters.reserve(numParams*force.getNumParticles());
        for (int i = 0; i < force.getNumParticles(); i++) {
            force.getParticleParameters(i, values);
            if (useCpuVector)
                vectorParameters.insert(vectorParameters.end(), values.begin(), values.end());
            else
                parameters.insert(parameters.end(), values.begin(), values.end());
        }
        for (int i = 0; i < force.getNumExclusions(); i++) {
            int a, b;
            force.getExclusionParticles(i, a, b);
            exclusions.insert(pairKey(a, b));
        }
    }
    double execute(ContextImpl& context, bool includeForces, bool includeEnergy) override {
        auto& data = *static_cast<MpiCpuData*>(context.getPlatformData());
        // A previous term may have failed while sizing a private buffer.
        // All rank communication belongs to the enclosing force request.
        if (data.workerFailed)
            return 0;
        MpiProfile::Timer timer(data.profile, MpiProfile::Nonbonded);
        auto& list = *data.neighbors;
        if (generation != list.getGeneration())
            updateExclusions(data);
        for (size_t i = 0; i < workers.size(); i++) {
            auto& worker = workers[i];
            worker.hits = data.balance.sampling ? data.balance.work[i].data() : nullptr;
            if (data.recordPairs)
                worker.trace.clear();
            else if (!worker.trace.empty())
                vector<array<int, 3>>().swap(worker.trace);
            worker.potential = 0;
            worker.evaluated = 0;
            worker.earlyPairs = 0;
            worker.failed = false;
            for (const auto& global : worker.globals) {
                double value = context.getParameter(global.first);
                if (worker.batch)
                    worker.batch->setGlobal(global.first, value);
                else
                    worker.expressions.setVariable(global.second, value);
            }
        }
        MpiNeighborList::PositionExchange halo(data);
        const size_t early = halo.end-halo.begin;
        const size_t count = list.getPairs().size()-early;
        if (!data.pool) {
            if (early) {
                computeRange(data, workers[0], nullptr, halo.begin, halo.end, includeForces, includeEnergy);
                workers[0].earlyPairs = workers[0].evaluated;
                halo.finish();
                computeRange(data, workers[0], nullptr, 0, halo.begin, includeForces, includeEnergy);
            }
            computeRange(data, workers[0], nullptr, halo.end, list.getPairs().size(), includeForces, includeEnergy);
        }
        else {
            // Give every worker an initial chunk, then let faster workers
            // claim more work. MPI and all profiling clocks stay on the host.
            const size_t block = min<size_t>(4096, max<size_t>(8, count/(16*workers.size())));
            atomic<size_t> next(block*workers.size());
            // The controlling thread drives MPI progress while workers
            // evaluate disjoint owned-only ranges. Publish the unpacked
            // positions before any worker takes a potentially remote block.
            mutex positions;
            unique_lock<mutex> gate(positions, defer_lock);
            if (early)
                gate.lock();
            data.pool->execute([&](ThreadPool&, int thread) {
                auto& worker = workers[thread];
                try {
                    auto& buffer = data.workerForces[thread];
                    if (data.clearWorkerForces) {
                        if (buffer.capacity()/4 > list.getNumSlots())
                            vector<Vec3>().swap(buffer);
                        buffer.assign(list.getNumSlots(), Vec3());
                    }
                    if (early) {
                        size_t first = halo.begin+early*thread/workers.size();
                        size_t last = halo.begin+early*(thread+1)/workers.size();
                        computeRange(data, worker, buffer.data(), first, last, includeForces, includeEnergy);
                        worker.earlyPairs = worker.evaluated;
                        // Acquire and release only once, outside the block loop.
                        lock_guard<mutex> ready(positions);
                    }
                    // Map the remaining logical blocks around the interval
                    // already computed. At most one block straddles the gap.
                    for (size_t start = thread*block; start < count; start = next.fetch_add(block, memory_order_relaxed)) {
                        size_t end = min(start+block, count);
                        if (start < halo.begin)
                            computeRange(data, worker, buffer.data(), start, min(end, halo.begin), includeForces, includeEnergy);
                        if (end > halo.begin)
                            computeRange(data, worker, buffer.data(), max(start, halo.begin)+early, end+early, includeForces, includeEnergy);
                    }
                }
                catch (...) {
                    worker.failed = true;
                }
            });
            if (early) {
                halo.finish();
                gate.unlock();
            }
            data.pool->waitForThreads();
            data.clearWorkerForces = false;
        }
        for (size_t i = 0; i < workers.size(); i++) {
            const auto& worker = workers[i];
            data.workerFailed |= worker.failed;
            data.potential += worker.potential;
            data.diagnostics.workerPairs[i] += worker.evaluated;
            if (data.profile.enabled) {
                data.profile.pairs += worker.evaluated;
                data.profile.earlyPairs += worker.earlyPairs;
                data.profile.workerPairs[i] += worker.evaluated;
            }
            if (data.recordPairs)
                data.diagnostics.evaluated.insert(data.diagnostics.evaluated.end(), worker.trace.begin(), worker.trace.end());
        }
        return 0; // One energy reduction over all selected terms in finishComputation.
    }
    void copyParametersToContext(ContextImpl&, const CustomNonbondedForce&, int, int) override {
        throw OpenMMException("MpiCpu requires a new Context for per-particle parameter or table changes");
    }
private:
    static void addPairForce(MpiCpuData& data, Vec3* buffer, const MpiNeighborList::Pair& pair, const Vec3& force) {
        if (buffer) {
            buffer[pair.first] += force;
            buffer[pair.second] -= force;
        }
        else {
            data.forces[pair.first] += force;
            data.neighbors->secondForce(data, pair.second) -= force;
        }
    }

    void computeRange(MpiCpuData& data, Worker& worker, Vec3* buffer, size_t start, size_t end,
                      bool includeForces, bool includeEnergy) const {
        if (worker.batch) {
            if (worker.batch->rvec.size() == 8)
                executeBatches<8>(data, worker, buffer, start, end, includeForces, includeEnergy);
            else
                executeBatches<4>(data, worker, buffer, start, end, includeForces, includeEnergy);
            return;
        }
        const auto& list = *data.neighbors;
        auto& expressions = worker.expressions;
        const auto& parameterIndices = worker.parameterIndices;
        double total = 0;
        size_t evaluated = 0;
        const auto& pairs = list.getPairs();
        auto skip = lower_bound(excluded.begin(), excluded.end(), start);
        for (size_t i = start; i < end; i++) {
            if (i == *skip) {
                ++skip;
                continue;
            }
            const auto& pair = pairs[i];
            Vec3 delta = list.displacement(data, pair);
            double r2 = delta.dot(delta);
            if (r2 >= cutoff*cutoff)
                continue;
            int a = data.owned[pair.first].id;
            int b = list.secondId(pair.second);
            evaluated++;
            if (worker.hits)
                worker.hits[pair.first]++;
            if (data.recordPairs)
                worker.trace.push_back({index, a, b});
            double r = sqrt(r2);
            expressions.setVariable(worker.distanceIndex, r);
            size_t width = parameterIndices.size();
            for (size_t k = 0; k < width; k++) {
                expressions.setVariable(parameterIndices[k].first, parameters[a*width+k]);
                expressions.setVariable(parameterIndices[k].second, parameters[b*width+k]);
            }
            if (includeEnergy)
                total += worker.energy.evaluate();
            if (includeForces) {
                // delta points from a to b, so F_a = dU/dr * delta/r.
                addPairForce(data, buffer, pair, delta*(worker.derivative.evaluate()/r));
            }
        }
        worker.potential += total;
        worker.evaluated += evaluated;
    }
    // Both precisions share the same sorted indices and end sentinel.
    // Retained rows preserve pair IDs even when their local slots change.
    void updateExclusions(const MpiCpuData& data) {
        const auto& list = *data.neighbors;
        const auto& pairs = list.getPairs();
        size_t first = list.remapExclusions(generation, excluded);
        if (!exclusions.empty())
            for (size_t i = first; i < pairs.size(); i++) {
                const auto& p = pairs[i];
                if (exclusions.count(pairKey(data.owned[p.first].id, list.secondId(p.second))))
                    excluded.push_back(i);
            }
        excluded.push_back(pairs.size());
        generation = list.getGeneration();
    }

    template<int Width>
    void executeBatches(MpiCpuData& data, Worker& worker, Vec3* buffer, size_t start, size_t end,
                        bool includeForces, bool includeEnergy) const {
        const auto& list = *data.neighbors;
        auto& batch = worker.batch;
        const auto& pairs = list.getPairs();
        MpiNeighborList::Pair slots[Width];
        Vec3 deltas[Width];
        double radii[Width];
        int used = 0;
        double total = 0;
        size_t evaluated = 0;
        auto flush = [&] {
            // Duplicate a valid lane so the tail never probes dummy table
            // indices or a zero distance. Only scatter the actual pairs.
            for (int lane = used; lane < Width; lane++) {
                batch->rvec[lane] = batch->rvec[0];
                for (size_t j = 0; j < numParams; j++) {
                    batch->vecParticle1Params[j*Width+lane] = batch->vecParticle1Params[j*Width];
                    batch->vecParticle2Params[j*Width+lane] = batch->vecParticle2Params[j*Width];
                }
            }
            auto result = batch->evaluate(includeForces, includeEnergy);
            for (int lane = 0; lane < used; lane++) {
                if (includeEnergy)
                    total += result.energy[lane];
                if (includeForces) {
                    Vec3 f = deltas[lane]*(result.derivative[lane]/radii[lane]);
                    addPairForce(data, buffer, slots[lane], f);
                }
            }
            evaluated += used;
            used = 0;
        };
        auto skip = lower_bound(excluded.begin(), excluded.end(), start);
        for (size_t i = start; i < end; i++) {
            if (i == *skip) {
                ++skip;
                continue;
            }
            const auto& p = pairs[i];
            Vec3 delta = list.displacement(data, p);
            double r2 = delta.dot(delta);
            if (r2 >= cutoff*cutoff)
                continue;
            int a = data.owned[p.first].id, b = list.secondId(p.second);
            if (worker.hits)
                worker.hits[p.first]++;
            if (data.recordPairs)
                worker.trace.push_back({index, a, b});
            slots[used] = p;
            deltas[used] = delta;
            radii[used] = sqrt(r2);
            batch->rvec[used] = float(radii[used]);
            for (size_t j = 0; j < numParams; j++) {
                batch->vecParticle1Params[j*Width+used] = vectorParameters[a*numParams+j];
                batch->vecParticle2Params[j*Width+used] = vectorParameters[b*numParams+j];
            }
            if (++used == Width)
                flush();
        }
        if (used)
            flush();
        worker.potential += total;
        worker.evaluated += evaluated;
    }

    const bool useCpuVector;
    size_t numParams;
    vector<Worker> workers;
    vector<float> vectorParameters;
    size_t generation = 0;
    vector<size_t> excluded;
    int index;
    double cutoff;
    vector<double> parameters;
    unordered_set<uint64_t> exclusions;
};
}

KernelImpl* OpenMM::createMpiCustomNonbondedKernel(const Platform& platform, bool useCpuVector, int threads) {
    return new CustomKernel(platform, useCpuVector, threads);
}

array<unsigned char, 20> OpenMM::validateMpiForces(const System& system, const Vec3* box, bool useCpuVector) {
    ForceFingerprint fingerprint;
    fingerprint.add(system.getNumForces());
    int topologyCount = 0;
    auto countEntries = [&](int count) {
        if (count > numeric_limits<int>::max()-topologyCount)
            throw OpenMMException("MpiCpu bonded interaction count exceeds the topology index limit");
        topologyCount += count;
    };
    map<string, double> defaults;
    for (int f = 0; f < system.getNumForces(); f++) {
        const Force& base = system.getForce(f);
        fingerprint.add(base.getForceGroup());
        if (typeid(base) == typeid(HarmonicBondForce)) {
            const auto& force = static_cast<const HarmonicBondForce&>(base);
            countEntries(force.getNumBonds());
            fingerprint.add(string("HarmonicBondForce"));
            fingerprint.add(force.usesPeriodicBoundaryConditions());
            fingerprint.add(force.getNumBonds());
            for (int i = 0; i < force.getNumBonds(); i++) {
                int a, b;
                double length, k;
                force.getBondParameters(i, a, b, length, k);
                if (min(a, b) < 0 || max(a, b) >= system.getNumParticles())
                    throw OpenMMException("Invalid HarmonicBondForce particle index");
                if (!isfinite(length) || length < 0 || !isfinite(k))
                    throw OpenMMException("Invalid HarmonicBondForce parameters");
                fingerprint.add(a);
                fingerprint.add(b);
                fingerprint.add(length);
                fingerprint.add(k);
            }
            continue;
        }
        if (typeid(base) == typeid(HarmonicAngleForce)) {
            const auto& force = static_cast<const HarmonicAngleForce&>(base);
            countEntries(force.getNumAngles());
            fingerprint.add(string("HarmonicAngleForce"));
            fingerprint.add(force.usesPeriodicBoundaryConditions());
            fingerprint.add(force.getNumAngles());
            for (int i = 0; i < force.getNumAngles(); i++) {
                int a, b, c;
                double angle, k;
                force.getAngleParameters(i, a, b, c, angle, k);
                if (min({a, b, c}) < 0 || max({a, b, c}) >= system.getNumParticles())
                    throw OpenMMException("Invalid HarmonicAngleForce particle index");
                // Match the allowance for rounded pi in HarmonicAngleForceImpl.
                if (!isfinite(angle) || angle < 0 || angle > M_PI*1.000001 || !isfinite(k))
                    throw OpenMMException("Invalid HarmonicAngleForce parameters");
                fingerprint.add(a);
                fingerprint.add(b);
                fingerprint.add(c);
                fingerprint.add(angle);
                fingerprint.add(k);
            }
            continue;
        }
        if (typeid(base) != typeid(CustomNonbondedForce))
            throw OpenMMException("Unsupported Force class: "+base.getName());
        fingerprint.add(string("CustomNonbondedForce"));
        const auto& force = static_cast<const CustomNonbondedForce&>(base);
        if (force.getNonbondedMethod() != CustomNonbondedForce::CutoffPeriodic ||
                force.getUseSwitchingFunction() || force.getUseLongRangeCorrection() ||
                force.getNumInteractionGroups() || force.getNumComputedValues() ||
                force.getNumEnergyParameterDerivatives())
            throw OpenMMException("MpiCpu requires CutoffPeriodic CustomNonbondedForce without switching, long-range "
                                  "correction, interaction groups, computed values or parameter derivatives");
        double cutoff = force.getCutoffDistance();
        if (!isfinite(cutoff) || cutoff <= 0 || cutoff*cutoff == 0 || !isfinite(1.44*cutoff*cutoff) ||
                (useCpuVector && cutoff > numeric_limits<float>::max()) ||
                cutoff > 0.5*min({box[0][0], box[1][1], box[2][2]}))
            throw OpenMMException("Invalid CustomNonbondedForce cutoff");
        if (force.getNumParticles() != system.getNumParticles())
            throw OpenMMException("Incorrect CustomNonbondedForce particle count");
        fingerprint.add(force.getEnergyFunction());
        fingerprint.add(cutoff);
        set<string> variables = {"r"};
        fingerprint.add(force.getNumGlobalParameters());
        for (int i = 0; i < force.getNumGlobalParameters(); i++) {
            const auto& name = force.getGlobalParameterName(i);
            double value = force.getGlobalParameterDefaultValue(i);
            if (!isfinite(value) || (useCpuVector && abs(value) > numeric_limits<float>::max()) ||
                    !variables.insert(name).second || defaults.emplace(name, value).first->second != value)
                throw OpenMMException("Invalid or conflicting global parameter "+name);
            fingerprint.add(name);
            fingerprint.add(value);
        }
        int width = force.getNumPerParticleParameters();
        fingerprint.add(width);
        for (int i = 0; i < width; i++) {
            const auto& name = force.getPerParticleParameterName(i);
            if (!variables.insert(name+"1").second || !variables.insert(name+"2").second)
                throw OpenMMException("Conflicting per-particle parameter "+name);
            fingerprint.add(name);
        }
        auto parsed = parseEnergy(force, useCpuVector, &fingerprint);
        checkVariables(parsed.getRootNode(), variables);
        auto radial = parsed.differentiate("r");
        if (useCpuVector) {
            // Fail on every rank before any rank enters kernel initialization.
            parsed.createCompiledVectorExpression(mpiVectorWidth());
            radial.createCompiledVectorExpression(mpiVectorWidth());
        }
        else
            radial.optimize();
        vector<double> values;
        for (int i = 0; i < system.getNumParticles(); i++) {
            force.getParticleParameters(i, values);
            if (values.size() != (size_t) width)
                throw OpenMMException("Incorrect CustomNonbondedForce parameter count");
            for (double value : values) {
                if (!isfinite(value))
                    throw OpenMMException("Nonfinite CustomNonbondedForce parameter");
                if (useCpuVector && abs(value) > numeric_limits<float>::max())
                    throw OpenMMException("CustomNonbondedForce parameter exceeds CpuVector range");
                fingerprint.add(value);
            }
        }
        unordered_set<uint64_t> excluded;
        fingerprint.add(force.getNumExclusions());
        for (int i = 0; i < force.getNumExclusions(); i++) {
            int a, b;
            force.getExclusionParticles(i, a, b);
            if (min(a, b) < 0 || max(a, b) >= system.getNumParticles() || !excluded.insert(pairKey(a, b)).second)
                throw OpenMMException("Invalid or duplicate CustomNonbondedForce exclusion");
            fingerprint.add(pairKey(a, b));
        }
    }
    array<unsigned char, 20> result;
    fingerprint.hash.Final();
    fingerprint.hash.GetHash(result.data());
    return result;
}
