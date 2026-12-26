#ifndef OPENMM_MPITESTUTILS_H_
#define OPENMM_MPITESTUTILS_H_

#include "MpiCpuPlatform.h"
#include "openmm/Context.h"

void verifyPairs(OpenMM::MpiCpuPlatform& platform, const OpenMM::Context& context,
                 const OpenMM::State& state, int rank, int size, int groups);
void verifyBonded(OpenMM::MpiCpuPlatform& platform, const OpenMM::Context& context, int groups);
void compareState(const OpenMM::State& actual, const OpenMM::State& reference, double tolerance);

#endif
