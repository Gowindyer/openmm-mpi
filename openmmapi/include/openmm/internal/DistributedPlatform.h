#ifndef OPENMM_DISTRIBUTEDPLATFORM_H_
#define OPENMM_DISTRIBUTEDPLATFORM_H_

#include "openmm/Platform.h"

namespace OpenMM {

class System;
class Integrator;

/**
 * A distributed platform must be selected explicitly.  It coordinates validation
 * before local Context checks, initializes its own velocities to zero, and
 * validates array sizes collectively in its state kernels.  Only the output
 * rank returns global particle vectors.
 */
class OPENMM_EXPORT DistributedPlatform : public Platform {
public:
    ~DistributedPlatform() override;
    virtual void contextPreflight(const System& system, const Integrator& integrator,
                                  const std::map<std::string, std::string>& properties,
                                  bool integratorInUse) const = 0;
    virtual bool isOutputRank(const Context& context) const = 0;
};

} // namespace OpenMM

#endif
