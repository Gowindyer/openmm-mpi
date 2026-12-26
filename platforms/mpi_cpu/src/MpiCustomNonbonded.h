#ifndef OPENMM_MPICUSTOMNONBONDED_H_
#define OPENMM_MPICUSTOMNONBONDED_H_

#include "openmm/kernels.h"
#include <array>

namespace OpenMM {

// Validation runs locally before any force-dependent collectives.
std::array<unsigned char, 20> validateMpiForces(const System& system, const Vec3* box, bool useCpuVector);
KernelImpl* createMpiCustomNonbondedKernel(const Platform& platform, bool useCpuVector, int threads);

} // namespace OpenMM

#endif
