#pragma once

#include "CoreMinimal.h"
#include "Kismet/BlueprintFunctionLibrary.h"
#include "AgentRenderBPLibrary.generated.h"

class UTextureRenderTarget2D;
class USceneCaptureComponent2D;

UCLASS()
class AGENTRENDERUE5_API UAgentRenderBPLibrary : public UBlueprintFunctionLibrary
{
    GENERATED_BODY()

public:
    /**
     * Disables UE Editor's background CPU throttling (`bThrottleCPUWhenNotForeground = false`)
     * so `-RenderOffScreen` daemons do NOT inject 20-33ms idle sleeps between RPCs.
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static void SetUnthrottledOffscreenMode();

    /**
     * Configures UE5 SceneCaptureComponent2D FEngineShowFlags for AI-Native rendering:
     *   Tier 0 = Default unmodified human viewport (for fair M0_PersistGPU baseline)
     *   Tier 1 = Strict AI-Native (strips wasted MotionBlur/EyeAdaptation/LensFlares/DOF/Grain/Vignette/TAA jitter; 0 dB loss)
     *   Tier 2 = Turbo AI-Fast (also strips Bloom/AO/SSR/VolumetricFog/GI/ReflectionEnv for ultra-fast <5ms AI iteration)
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static void ConfigureAINativeShowFlags(USceneCaptureComponent2D* CaptureComp, int32 Tier);

    /** Use one static time and sample index for opted-in captures in this editor session. Disable before motion. */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static void SetStillSampleIndex(USceneCaptureComponent2D* CaptureComp, bool bEnabled);

    /**
     * Enables or disables UE 5.9 Hardware Path Tracing on a SceneCaptureComponent2D.
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static void SetPathTracingMode(USceneCaptureComponent2D* CaptureComp, bool bEnablePathTracing);

    /**
     * Synchronous unified-memory RenderTarget2D readback directly into caller-allocated Straight-RGBA8 buffer.
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool ReadRenderTargetToPtr(
        UTextureRenderTarget2D* RenderTarget,
        int64 OutRGBA8Ptr,
        int32 MaxBytes,
        bool bForceOpaqueAlpha = true
    );

    /**
     * Captures SceneCaptureComponent2D and immediately reads its RenderTarget into OutRGBA8Ptr.
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool CaptureAndReadToPtr(
        USceneCaptureComponent2D* CaptureComp,
        int64 OutRGBA8Ptr,
        int32 MaxBytes,
        bool bForceOpaqueAlpha = true
    );

    /** Captures one frame and waits for GPU completion, without reading or encoding it. */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool CaptureSceneAndWait(USceneCaptureComponent2D* CaptureComp);

    /**
     * Non-blocking RHI async pipeline stage 1:
     * Enqueues CaptureScene() + FRHIGPUTextureReadback::EnqueueCopy into ping-pong slot (0 or 1)
     * WITHOUT stalling the GameThread (zero FlushRenderingCommands!).
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool EnqueueCaptureAndCopy(USceneCaptureComponent2D* CaptureComp, int32 SlotIndex);

    /**
     * Non-blocking RHI async pipeline stage 2:
     * Locks the previously enqueued FRHIGPUTextureReadback slot (0 or 1), swizzles BGRA8 -> Straight RGBA8
     * in parallel across Apple Silicon cores directly into OutRGBA8Ptr, and unlocks.
     */
    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool ResolveReadbackToPtr(
        int32 SlotIndex,
        int32 Width,
        int32 Height,
        int64 OutRGBA8Ptr,
        int32 MaxBytes,
        bool bForceOpaqueAlpha = true
    );
};
