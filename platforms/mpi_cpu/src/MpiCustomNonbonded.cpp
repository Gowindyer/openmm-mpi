#include "MpiCustomNonbonded.h"
#include "MpiNeighborList.h"
#include "CpuCustomNonbondedVector.h"
#include "ReferenceTabulatedFunction.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/CompiledExpressionSet.h"
#include "openmm/internal/ContextImpl.h"
#include "openmm/internal/hardware.h"
#include "lepton/Parser.h"
#include "lepton/ParsedExpression.h"
#include "lepton/Operation.h"
#include "SHA1.h"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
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

class CustomKernel final : public CalcCustomNonbondedForceKernel {
public:
    CustomKernel(const Platform& platform, bool useCpuVector) :
            CalcCustomNonbondedForceKernel(Name(), platform), useCpuVector(useCpuVector) {}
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
        if (useCpuVector) {
            int width = mpiVectorWidth();
            batch = make_unique<CpuCustomNonbondedVector>(parsed.createCompiledVectorExpression(width),
                    radial.createCompiledVectorExpression(width), names, vector<string>());
        }
        else {
            energy = parsed.createCompiledExpression();
            derivative = radial.createCompiledExpression();
            expressions.registerExpression(energy);
            expressions.registerExpression(derivative);
            distanceIndex = expressions.getVariableIndex("r");
            for (const auto& name : names)
                parameterIndices.emplace_back(expressions.getVariableIndex(name+"1"), expressions.getVariableIndex(name+"2"));
        }
        for (int i = 0; i < force.getNumGlobalParameters(); i++) {
            auto name = force.getGlobalParameterName(i);
            globals.emplace_back(name, useCpuVector ? -1 : expressions.getVariableIndex(name));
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
        MpiProfile::Timer timer(data.profile, MpiProfile::Nonbonded);
        auto& list = *data.neighbors;
        if (generation != list.getGeneration())
            updateExclusions(data);
        if (batch) {
            for (const auto& global : globals)
                batch->setGlobal(global.first, context.getParameter(global.first));
            if (batch->rvec.size() == 8)
                executeBatches<8>(data, includeForces, includeEnergy);
            else
                executeBatches<4>(data, includeForces, includeEnergy);
            return 0;
        }
        for (const auto& global : globals)
            expressions.setVariable(global.second, context.getParameter(global.first));
        double total = 0;
        size_t evaluated = 0;
        const auto& pairs = list.getPairs();
        auto skip = excluded.begin();
        for (size_t i = 0; i < pairs.size(); i++) {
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
            if (data.recordPairs)
                data.diagnostics.evaluated.push_back({index, a, b});
            double r = sqrt(r2);
            expressions.setVariable(distanceIndex, r);
            size_t width = parameterIndices.size();
            for (size_t k = 0; k < width; k++) {
                expressions.setVariable(parameterIndices[k].first, parameters[a*width+k]);
                expressions.setVariable(parameterIndices[k].second, parameters[b*width+k]);
            }
            if (includeEnergy)
                total += energy.evaluate();
            if (includeForces) {
                // delta points from a to b, so F_a = dU/dr * delta/r.
                Vec3 f = delta*(derivative.evaluate()/r);
                data.forces[pair.first] += f;
                list.secondForce(data, pair.second) -= f;
            }
        }
        data.potential += total;
        if (data.profile.enabled)
            data.profile.pairs += evaluated;
        return 0; // One energy reduction over all selected terms in finishComputation.
    }
    void copyParametersToContext(ContextImpl&, const CustomNonbondedForce&, int, int) override {
        throw OpenMMException("MpiCpu requires a new Context for per-particle parameter or table changes");
    }
private:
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
    void executeBatches(MpiCpuData& data, bool includeForces, bool includeEnergy) {
        auto& list = *data.neighbors;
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
                    data.forces[slots[lane].first] += f;
                    list.secondForce(data, slots[lane].second) -= f;
                }
            }
            evaluated += used;
            used = 0;
        };
        auto skip = excluded.begin();
        for (size_t i = 0; i < pairs.size(); i++) {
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
            if (data.recordPairs)
                data.diagnostics.evaluated.push_back({index, a, b});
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
        data.potential += total;
        if (data.profile.enabled)
            data.profile.pairs += evaluated;
    }

    const bool useCpuVector;
    size_t numParams;
    unique_ptr<CpuCustomNonbondedVector> batch;
    vector<float> vectorParameters;
    size_t generation = 0;
    vector<size_t> excluded;
    int index, distanceIndex;
    double cutoff;
    Lepton::CompiledExpression energy, derivative;
    CompiledExpressionSet expressions;
    vector<pair<string, int>> globals;
    vector<pair<int, int>> parameterIndices;
    vector<double> parameters;
    unordered_set<uint64_t> exclusions;
};
}

KernelImpl* OpenMM::createMpiCustomNonbondedKernel(const Platform& platform, bool useCpuVector) {
    return new CustomKernel(platform, useCpuVector);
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
