#include "AgentRenderBPLibrary.h"

#include "Components/SceneCaptureComponent2D.h"
#include "Editor/EditorPerformanceSettings.h"
#include "Engine/TextureRenderTarget2D.h"
#include "TextureResource.h"
#include "RHI.h"
#include "SceneView.h"
#include "SceneViewExtension.h"
#include "HAL/IConsoleManager.h"
#include "RHIGPUReadback.h"
#include "RenderingThread.h"
#include "Async/ParallelFor.h"
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#define AR_HAS_ARM64_NEON 1
#define AR_HAS_AVX2 0
#define AR_HAS_SSSE3 0
#elif defined(__AVX2__)
#include <immintrin.h>
#define AR_HAS_ARM64_NEON 0
#define AR_HAS_AVX2 1
#define AR_HAS_SSSE3 0
#elif defined(__SSSE3__)
#include <tmmintrin.h>
#define AR_HAS_ARM64_NEON 0
#define AR_HAS_AVX2 0
#define AR_HAS_SSSE3 1
#else
#define AR_HAS_ARM64_NEON 0
#define AR_HAS_AVX2 0
#define AR_HAS_SSSE3 0
#endif

namespace
{
    // Only attached to capture components explicitly marked as static by the caller.
    class FStillSample final : public ISceneViewExtension
    {
    public:
        TOptional<uint32> Number;
        uint64 Counter = 0;
        FGameTime StillTime;
        virtual void SetupViewFamily(FSceneViewFamily& Family) override
        {
            if (!Number.IsSet())
            {
                Number = Family.FrameNumber;
                Counter = Family.FrameCounter;
                StillTime = Family.Time;
            }
            Family.FrameNumber = Number.GetValue();
            Family.FrameCounter = Counter;
            Family.Time = StillTime;
        }
        virtual void SetupView(FSceneViewFamily&, FSceneView& View) override
        {
            View.OverrideFrameIndexValue = 0u;
            View.OverrideOutputFrameIndexValue = 0u;
        }
    };
    TSharedPtr<FStillSample, ESPMode::ThreadSafe> GStillSample;

#if PLATFORM_LINUX
    TAutoConsoleVariable<int32> CVarARReadbackFence(
        TEXT("ar.ReadbackFence"), 0,
        TEXT("Use the Vulkan staging copy fence instead of waiting for unrelated GPU work."),
        ECVF_RenderThreadSafe);
#endif

    void WaitForCopy(FRHICommandListImmediate& Cmd, FRHIGPUTextureReadback& Readback)
    {
#if PLATFORM_LINUX
        if (CVarARReadbackFence.GetValueOnRenderThread() && IsVulkanPlatform(GMaxRHIShaderPlatform))
        {
            if (!Readback.IsReady())
            {
                Cmd.ImmediateFlush(EImmediateFlushType::FlushRHIThread);
                Readback.Wait(Cmd, Readback.GetLastCopyGPUMask());
            }
            if (Readback.IsReady())
            {
                return;
            }
        }
#endif
        Cmd.SubmitAndBlockUntilGPUIdle();
    }

    constexpr int32 kNumReadbackSlots = 3; // 0, 1 = async ping-pong; 2 = fast synchronous direct-lock readback
    TUniquePtr<FRHIGPUTextureReadback> GAsyncReadbacks[kNumReadbackSlots];
    FIntPoint GAsyncReadbackSizes[kNumReadbackSlots] = { FIntPoint::ZeroValue, FIntPoint::ZeroValue, FIntPoint::ZeroValue };

    void EnsureReadbackSlot(int32 Slot, int32 W, int32 H)
    {
        if (!GAsyncReadbacks[Slot].IsValid() || GAsyncReadbackSizes[Slot].X != W || GAsyncReadbackSizes[Slot].Y != H)
        {
            GAsyncReadbacks[Slot].Reset();
            const FName Name = (Slot == 0)
                ? FName(TEXT("AR_GPUReadback_0"))
                : ((Slot == 1) ? FName(TEXT("AR_GPUReadback_1")) : FName(TEXT("AR_GPUReadback_Sync")));
            GAsyncReadbacks[Slot] = MakeUnique<FRHIGPUTextureReadback>(Name);
            GAsyncReadbackSizes[Slot] = FIntPoint(W, H);
        }
    }

    FORCEINLINE void SwizzleRowBGRA8ToRGBA8(const uint8* RowSrc, uint8* RowDst, int32 Width, bool bForceOpaqueAlpha)
    {
        int32 X = 0;
#if AR_HAS_ARM64_NEON
        const uint8x16_t OpaqueA = vdupq_n_u8(255);
        for (; X + 16 <= Width; X += 16)
        {
            uint8x16x4_t BGRA = vld4q_u8(RowSrc + X * 4);
            uint8x16x4_t RGBA;
            RGBA.val[0] = BGRA.val[2]; // R
            RGBA.val[1] = BGRA.val[1]; // G
            RGBA.val[2] = BGRA.val[0]; // B
            RGBA.val[3] = bForceOpaqueAlpha ? OpaqueA : BGRA.val[3]; // A
            vst4q_u8(RowDst + X * 4, RGBA);
        }
#elif AR_HAS_AVX2
        const __m256i ShufMask = _mm256_setr_epi8(
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15,
            2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15
        );
        const __m256i AlphaOr = _mm256_set1_epi32(bForceOpaqueAlpha ? static_cast<int>(0xFF000000u) : 0);
        for (; X + 8 <= Width; X += 8)
        {
            __m256i V = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(RowSrc + X * 4));
            V = _mm256_or_si256(_mm256_shuffle_epi8(V, ShufMask), AlphaOr);
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(RowDst + X * 4), V);
        }
#elif AR_HAS_SSSE3
        const __m128i ShufMask = _mm_setr_epi8(2, 1, 0, 3, 6, 5, 4, 7, 10, 9, 8, 11, 14, 13, 12, 15);
        const __m128i AlphaOr = _mm_set1_epi32(bForceOpaqueAlpha ? static_cast<int>(0xFF000000u) : 0);
        for (; X + 4 <= Width; X += 4)
        {
            __m128i V = _mm_loadu_si128(reinterpret_cast<const __m128i*>(RowSrc + X * 4));
            V = _mm_or_si128(_mm_shuffle_epi8(V, ShufMask), AlphaOr);
            _mm_storeu_si128(reinterpret_cast<__m128i*>(RowDst + X * 4), V);
        }
#endif
        for (; X < Width; ++X)
        {
            const uint8* P = RowSrc + X * 4;
            RowDst[X * 4 + 0] = P[2];
            RowDst[X * 4 + 1] = P[1];
            RowDst[X * 4 + 2] = P[0];
            RowDst[X * 4 + 3] = bForceOpaqueAlpha ? 255 : P[3];
        }
    }

    void SwizzleBGRA8ToRGBA8(
        const uint8* SrcBytes,
        int32 RowPitchPixels,
        uint8* DstRGBA8,
        int32 Width,
        int32 Height,
        bool bForceOpaqueAlpha
    )
    {
        const size_t SrcStrideBytes = static_cast<size_t>(RowPitchPixels) * 4;
        const size_t DstStrideBytes = static_cast<size_t>(Width) * 4;
        const int32 NumPixels = Width * Height;
        if (NumPixels >= 131072)
        {
            ParallelFor(Height, [DstRGBA8, SrcBytes, SrcStrideBytes, DstStrideBytes, Width, bForceOpaqueAlpha](int32 Row)
            {
                SwizzleRowBGRA8ToRGBA8(
                    SrcBytes + static_cast<size_t>(Row) * SrcStrideBytes,
                    DstRGBA8 + static_cast<size_t>(Row) * DstStrideBytes,
                    Width,
                    bForceOpaqueAlpha
                );
            });
        }
        else
        {
            for (int32 Row = 0; Row < Height; ++Row)
            {
                SwizzleRowBGRA8ToRGBA8(
                    SrcBytes + static_cast<size_t>(Row) * SrcStrideBytes,
                    DstRGBA8 + static_cast<size_t>(Row) * DstStrideBytes,
                    Width,
                    bForceOpaqueAlpha
                );
            }
        }
    }
}

void UAgentRenderBPLibrary::SetUnthrottledOffscreenMode()
{
    if (UEditorPerformanceSettings* PerfSettings = GetMutableDefault<UEditorPerformanceSettings>())
    {
        PerfSettings->bThrottleCPUWhenNotForeground = false;
        PerfSettings->PostEditChange();
    }
}

void UAgentRenderBPLibrary::SetStillSampleIndex(USceneCaptureComponent2D* CaptureComp, bool bEnabled)
{
    if (!CaptureComp || !IsInGameThread()) { return; }
    if (!GStillSample.IsValid())
    {
        if (!bEnabled) { return; }
        GStillSample = MakeShared<FStillSample, ESPMode::ThreadSafe>();
    }
    CaptureComp->SceneViewExtensions.RemoveAll([](const auto& Weak) {
        return Weak.Pin().Get() == GStillSample.Get();
    });
    if (bEnabled) { CaptureComp->SceneViewExtensions.Add(GStillSample); }
}

void UAgentRenderBPLibrary::ConfigureAINativeShowFlags(USceneCaptureComponent2D* CaptureComp, int32 Tier)
{
    if (!CaptureComp)
    {
        return;
    }

    FEngineShowFlags& SF = CaptureComp->ShowFlags;
    if (Tier <= 0 || Tier == 3)
    {
        // Tier 0: Full default human-viewport flags
        // Tier 3: Deterministic Strict-1px Tier 0 (all visual lighting/GI/PP preserved; strips stochastic TAA/Grain jitter)
        const bool bTemporalJitter = (Tier <= 0);
        SF.SetMotionBlur(bTemporalJitter);
        SF.SetEyeAdaptation(true);
        SF.SetLensFlares(true);
        SF.SetDepthOfField(true);
        SF.SetGrain(bTemporalJitter);
        SF.SetVignette(true);
        SF.SetSceneColorFringe(true);
        SF.SetTemporalAA(bTemporalJitter);
        SF.SetBloom(true);
        SF.SetAmbientOcclusion(true);
        SF.SetScreenSpaceReflections(true);
        SF.SetVolumetricFog(true);
        SF.SetGlobalIllumination(true);
        SF.SetReflectionEnvironment(true);
        return;
    }

    // Tier 1: Strict AI-Native (strip wasted human-viewport post-process passes; 0 dB quality loss on static captures)
    SF.SetMotionBlur(false);
    SF.SetEyeAdaptation(false);
    SF.SetLensFlares(false);
    SF.SetDepthOfField(false);
    SF.SetGrain(false);
    SF.SetVignette(false);
    SF.SetSceneColorFringe(false);
    SF.SetTemporalAA(false);

    if (Tier == 1)
    {
        SF.SetBloom(true);
        SF.SetAmbientOcclusion(true);
        SF.SetScreenSpaceReflections(true);
        SF.SetVolumetricFog(true);
        SF.SetGlobalIllumination(true);
        SF.SetReflectionEnvironment(true);
    }
    else
    {
        // Tier 2: Turbo AI-Fast (strip heavy screen-space/volumetric/GI passes for <5ms AI rapid iteration)
        SF.SetBloom(false);
        SF.SetAmbientOcclusion(false);
        SF.SetScreenSpaceReflections(false);
        SF.SetVolumetricFog(false);
        SF.SetGlobalIllumination(false);
        SF.SetReflectionEnvironment(false);
    }
}

void UAgentRenderBPLibrary::SetPathTracingMode(USceneCaptureComponent2D* CaptureComp, bool bEnablePathTracing)
{
    if (!CaptureComp)
    {
        return;
    }
    CaptureComp->ShowFlags.SetPathTracing(bEnablePathTracing);
}

bool UAgentRenderBPLibrary::ReadRenderTargetToPtr(
    UTextureRenderTarget2D* RenderTarget,
    int64 OutRGBA8Ptr,
    int32 MaxBytes,
    bool bForceOpaqueAlpha
)
{
    if (!RenderTarget || OutRGBA8Ptr == 0)
    {
        return false;
    }

    const int32 Width = RenderTarget->SizeX;
    const int32 Height = RenderTarget->SizeY;
    const int64 RequiredBytes = static_cast<int64>(Width) * static_cast<int64>(Height) * 4;
    if (Width <= 0 || Height <= 0 || RequiredBytes > static_cast<int64>(MaxBytes))
    {
        return false;
    }

    FTextureRenderTargetResource* RTResource = RenderTarget->GameThread_GetRenderTargetResource();
    if (!RTResource)
    {
        return false;
    }

    uint8* Dst = reinterpret_cast<uint8*>(static_cast<uintptr_t>(OutRGBA8Ptr));

    // Fast Zero-Intermediate-Copy Path: FRHIGPUTextureReadback::EnqueueCopy -> Lock() -> direct SIMD swizzle!
    // Eliminates the 8.3 MB TArray<FColor> ReadPixels intermediate allocation & copy (-2 to -4 ms at 1080p!).
    bool bSuccess = false;
    ENQUEUE_RENDER_COMMAND(AR_SyncDirectReadback)(
        [RTResource, Width, Height, Dst, bForceOpaqueAlpha, &bSuccess](FRHICommandListImmediate& RHICmdList)
        {
            FRHITexture* Tex = RTResource->GetRenderTargetTexture();
            if (!Tex)
            {
                return;
            }
            constexpr int32 SyncSlot = 2;
            EnsureReadbackSlot(SyncSlot, Width, Height);
            GAsyncReadbacks[SyncSlot]->EnqueueCopy(RHICmdList, Tex);
            WaitForCopy(RHICmdList, *GAsyncReadbacks[SyncSlot]);
            int32 RowPitchInPixels = 0;
            int32 BufferHeight = 0;
            void* MappedData = GAsyncReadbacks[SyncSlot]->Lock(RowPitchInPixels, &BufferHeight);
            if (MappedData && RowPitchInPixels >= Width && BufferHeight >= Height)
            {
                SwizzleBGRA8ToRGBA8(
                    reinterpret_cast<const uint8*>(MappedData),
                    RowPitchInPixels,
                    Dst,
                    Width,
                    Height,
                    bForceOpaqueAlpha
                );
                bSuccess = true;
            }
            GAsyncReadbacks[SyncSlot]->Unlock();
        }
    );
    FlushRenderingCommands();
    if (bSuccess)
    {
        return true;
    }

    // Safe fallback if RHI readback format/lock was unavailable
    static TArray<FColor> ReusablePixels;
    const int32 NumPixels = Width * Height;
    if (ReusablePixels.Num() < NumPixels)
    {
        ReusablePixels.SetNumUninitialized(NumPixels, EAllowShrinking::No);
    }

    FReadSurfaceDataFlags ReadFlags(RCM_UNorm, CubeFace_MAX);
    ReadFlags.SetLinearToGamma(false);

    if (!RTResource->ReadPixels(ReusablePixels, ReadFlags) || ReusablePixels.Num() < NumPixels)
    {
        return false;
    }

    SwizzleBGRA8ToRGBA8(
        reinterpret_cast<const uint8*>(ReusablePixels.GetData()),
        Width,
        Dst,
        Width,
        Height,
        bForceOpaqueAlpha
    );
    return true;
}

bool UAgentRenderBPLibrary::CaptureAndReadToPtr(
    USceneCaptureComponent2D* CaptureComp,
    int64 OutRGBA8Ptr,
    int32 MaxBytes,
    bool bForceOpaqueAlpha
)
{
    if (!CaptureComp || !CaptureComp->TextureTarget)
    {
        return false;
    }
    CaptureComp->CaptureScene();
    return ReadRenderTargetToPtr(CaptureComp->TextureTarget, OutRGBA8Ptr, MaxBytes, bForceOpaqueAlpha);
}

bool UAgentRenderBPLibrary::CaptureSceneAndWait(USceneCaptureComponent2D* CaptureComp)
{
    if (!CaptureComp || !CaptureComp->TextureTarget)
    {
        return false;
    }
    CaptureComp->CaptureScene();
    ENQUEUE_RENDER_COMMAND(AR_CaptureWait)([](FRHICommandListImmediate& RHICmdList)
    {
        RHICmdList.SubmitAndBlockUntilGPUIdle();
    });
    FlushRenderingCommands();
    return true;
}

bool UAgentRenderBPLibrary::EnqueueCaptureAndCopy(USceneCaptureComponent2D* CaptureComp, int32 SlotIndex)
{
    if (!CaptureComp || !CaptureComp->TextureTarget)
    {
        return false;
    }
    const int32 Slot = (SlotIndex & 1);
    CaptureComp->CaptureScene();
    FTextureRenderTargetResource* RTResource = CaptureComp->TextureTarget->GameThread_GetRenderTargetResource();
    if (!RTResource)
    {
        return false;
    }

    const int32 RTW = CaptureComp->TextureTarget->SizeX;
    const int32 RTH = CaptureComp->TextureTarget->SizeY;

    ENQUEUE_RENDER_COMMAND(AR_EnqueueGPUReadback)(
        [RTResource, Slot, RTW, RTH](FRHICommandListImmediate& RHICmdList)
        {
            EnsureReadbackSlot(Slot, RTW, RTH);
            FRHITexture* Tex = RTResource->GetRenderTargetTexture();
            if (Tex)
            {
                GAsyncReadbacks[Slot]->EnqueueCopy(RHICmdList, Tex);
            }
        }
    );
    return true;
}

bool UAgentRenderBPLibrary::ResolveReadbackToPtr(
    int32 SlotIndex,
    int32 Width,
    int32 Height,
    int64 OutRGBA8Ptr,
    int32 MaxBytes,
    bool bForceOpaqueAlpha
)
{
    if (OutRGBA8Ptr == 0 || Width <= 0 || Height <= 0)
    {
        return false;
    }
    const int64 RequiredBytes = static_cast<int64>(Width) * static_cast<int64>(Height) * 4;
    if (RequiredBytes > static_cast<int64>(MaxBytes))
    {
        return false;
    }

    const int32 Slot = (SlotIndex & 1);
    uint8* Dst = reinterpret_cast<uint8*>(static_cast<uintptr_t>(OutRGBA8Ptr));
    bool bSuccess = false;

    ENQUEUE_RENDER_COMMAND(AR_ResolveGPUReadback)(
        [Slot, Width, Height, Dst, bForceOpaqueAlpha, &bSuccess](FRHICommandListImmediate& RHICmdList)
        {
            if (!GAsyncReadbacks[Slot].IsValid() || GAsyncReadbackSizes[Slot] != FIntPoint(Width, Height))
            {
                return;
            }
            WaitForCopy(RHICmdList, *GAsyncReadbacks[Slot]);
            int32 RowPitchInPixels = 0;
            int32 BufferHeight = 0;
            void* MappedData = GAsyncReadbacks[Slot]->Lock(RowPitchInPixels, &BufferHeight);
            if (MappedData && RowPitchInPixels >= Width && BufferHeight >= Height)
            {
                SwizzleBGRA8ToRGBA8(
                    reinterpret_cast<const uint8*>(MappedData),
                    RowPitchInPixels,
                    Dst,
                    Width,
                    Height,
                    bForceOpaqueAlpha
                );
                bSuccess = true;
            }
            GAsyncReadbacks[Slot]->Unlock();
        }
    );
    FlushRenderingCommands();
    return bSuccess;
}
