using UnrealBuildTool;

public class AgentRenderUE5 : ModuleRules
{
    public AgentRenderUE5(ReadOnlyTargetRules Target) : base(Target)
    {
        PCHUsage = ModuleRules.PCHUsageMode.UseExplicitOrSharedPCHs;

        PublicDependencyModuleNames.AddRange(new string[]
        {
            "Core",
            "CoreUObject",
            "Engine",
            "RenderCore",
            "RHI",
            "UnrealEd"
        });
    }
}
