
/* Portions copyright (c) 2009-2022 Stanford University and Simbios.
 * Contributors: Peter Eastman
 *
 * Permission is hereby granted, free of charge, to any person obtaining
 * a copy of this software and associated documentation files (the
 * "Software"), to deal in the Software without restriction, including
 * without limitation the rights to use, copy, modify, merge, publish,
 * distribute, sublicense, and/or sell copies of the Software, and to
 * permit persons to whom the Software is furnished to do so, subject
 * to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included
 * in all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS
 * OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF
 * MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.
 * IN NO EVENT SHALL THE AUTHORS, CONTRIBUTORS OR COPYRIGHT HOLDERS BE
 * LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION
 * OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION
 * WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */


#ifndef OPENMM_CPU_CUSTOM_NONBONDED_VECTOR_H_
#define OPENMM_CPU_CUSTOM_NONBONDED_VECTOR_H_

#include "lepton/CompiledVectorExpression.h"
#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace OpenMM {

// The SIMD expression kernel shared by CpuCustomNonbondedForce's spatial
// blocks and MPI's compact pair batches. Each lane is one independent pair.
// Lepton binds directly to the input buffers, which must not be moved.
class CpuCustomNonbondedVector {
public:
    CpuCustomNonbondedVector(const Lepton::CompiledVectorExpression& energy,
                             const Lepton::CompiledVectorExpression& force,
                             const std::vector<std::string>& parameters,
                             const std::vector<std::string>& computed) :
            energyVecExpression(energy), forceVecExpression(force) {
        const int width = energy.getWidth();
        rvec.resize(width);
        std::map<std::string, float*> variables;
        variables["r"] = rvec.data();
        auto bind = [&](const std::vector<std::string>& names, std::vector<float>& first, std::vector<float>& second) {
            first.resize(width*names.size());
            second.resize(width*names.size());
            for (size_t i = 0; i < names.size(); i++) {
                variables[names[i]+"1"] = &first[i*width];
                variables[names[i]+"2"] = &second[i*width];
            }
        };
        bind(parameters, vecParticle1Params, vecParticle2Params);
        bind(computed, vecParticle1Values, vecParticle2Values);
        energyVecExpression.setVariableLocations(variables);
        forceVecExpression.setVariableLocations(variables);
    }
    CpuCustomNonbondedVector(const CpuCustomNonbondedVector&) = delete;
    CpuCustomNonbondedVector& operator=(const CpuCustomNonbondedVector&) = delete;

    void setGlobal(const std::string& name, double value) {
        for (auto* expression : {&energyVecExpression, &forceVecExpression})
            if (expression->getVariables().count(name))
                std::fill_n(expression->getVariablePointer(name), rvec.size(), float(value));
    }

    struct Result {
        const float* derivative;
        const float* energy;
    };
    Result evaluate(bool includeForce, bool includeEnergy) const {
        return {includeForce ? forceVecExpression.evaluate() : nullptr,
                includeEnergy ? energyVecExpression.evaluate() : nullptr};
    }

    std::vector<float> rvec, vecParticle1Params, vecParticle2Params, vecParticle1Values, vecParticle2Values;
private:
    Lepton::CompiledVectorExpression energyVecExpression, forceVecExpression;
};

} // namespace OpenMM

#endif
