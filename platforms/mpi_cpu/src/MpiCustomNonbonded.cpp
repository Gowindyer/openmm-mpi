#include "MpiCustomNonbonded.h"
#include "MpiNeighborList.h"
#include "ReferenceTabulatedFunction.h"
#include "openmm/HarmonicAngleForce.h"
#include "openmm/HarmonicBondForce.h"
#include "openmm/OpenMMException.h"
#include "openmm/internal/CompiledExpressionSet.h"
#include "openmm/internal/ContextImpl.h"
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
Lepton::ParsedExpression parseEnergy(const CustomNonbondedForce& force, ForceFingerprint* fingerprint = nullptr) {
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
    explicit CustomKernel(const Platform& platform) : CalcCustomNonbondedForceKernel(Name(), platform) {}
    void initialize(const System& system, const CustomNonbondedForce& force) override {
        for (index = 0; index < system.getNumForces(); index++)
            if (&system.getForce(index) == &force)
                break;
        cutoff = force.getCutoffDistance();
        auto parsed = parseEnergy(force);
        energy = parsed.createCompiledExpression();
        derivative = parsed.differentiate("r").createCompiledExpression();
        expressions.registerExpression(energy);
        expressions.registerExpression(derivative);
        distanceIndex = expressions.getVariableIndex("r");
        for (int i = 0; i < force.getNumGlobalParameters(); i++) {
            auto name = force.getGlobalParameterName(i);
            globals.emplace_back(name, expressions.getVariableIndex(name));
        }
        for (int i = 0; i < force.getNumPerParticleParameters(); i++) {
            const auto& name = force.getPerParticleParameterName(i);
            parameterIndices.emplace_back(expressions.getVariableIndex(name+"1"), expressions.getVariableIndex(name+"2"));
        }
        vector<double> values;
        parameters.reserve(parameterIndices.size()*force.getNumParticles());
        for (int i = 0; i < force.getNumParticles(); i++) {
            force.getParticleParameters(i, values);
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
        for (const auto& global : globals)
            expressions.setVariable(global.second, context.getParameter(global.first));
        double total = 0;
        size_t evaluated = 0;
        for (const auto& pair : list.getPairs()) {
            int a = data.owned[pair.first].id;
            int b = list.secondId(data, pair.second);
            if (exclusions.count(pairKey(a, b)))
                continue;
            Vec3 delta = list.displacement(data, pair);
            double r2 = delta.dot(delta);
            if (r2 >= cutoff*cutoff)
                continue;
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

KernelImpl* OpenMM::createMpiCustomNonbondedKernel(const Platform& platform) {
    return new CustomKernel(platform);
}

array<unsigned char, 20> OpenMM::validateMpiForces(const System& system, const Vec3* box) {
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
            if (!isfinite(value) || !variables.insert(name).second || defaults.emplace(name, value).first->second != value)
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
        auto parsed = parseEnergy(force, &fingerprint);
        checkVariables(parsed.getRootNode(), variables);
        parsed.differentiate("r").optimize();
        vector<double> values;
        for (int i = 0; i < system.getNumParticles(); i++) {
            force.getParticleParameters(i, values);
            if (values.size() != (size_t) width)
                throw OpenMMException("Incorrect CustomNonbondedForce parameter count");
            for (double value : values) {
                if (!isfinite(value))
                    throw OpenMMException("Nonfinite CustomNonbondedForce parameter");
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
