using UnrealBuildTool;

public class AgentRenderViewport : ModuleRules
{
    public AgentRenderViewport(ReadOnlyTargetRules target) : base(target)
    {
        PCHUsage = PCHUsageMode.UseExplicitOrSharedPCHs;
        PrivateDependencyModuleNames.AddRange(new[] {
            "Core", "CoreUObject", "Engine", "RenderCore", "RHI", "Slate", "SlateCore"
        });
    }
}
