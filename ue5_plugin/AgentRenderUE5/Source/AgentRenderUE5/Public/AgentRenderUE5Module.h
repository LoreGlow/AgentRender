#pragma once

#include "Modules/ModuleManager.h"

class FAgentRenderUE5Module : public IModuleInterface
{
public:
    virtual void StartupModule() override;
    virtual void ShutdownModule() override;
};
