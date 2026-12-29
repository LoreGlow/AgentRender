#include "CoreMinimal.h"
#include "Engine/Engine.h"
#include "Engine/GameViewportClient.h"
#include "Framework/Application/SlateApplication.h"
#include "Rendering/SlateRenderer.h"
#include "Slate/SlateViewportProvider.h"
#include "RHIGPUReadback.h"
#include "RenderingThread.h"
#include "Misc/CommandLine.h"
#include "Misc/CoreDelegates.h"
#include "Modules/ModuleManager.h"
#include <atomic>
#include <sys/file.h>
#include <sys/mman.h>
#include <unistd.h>
#include <time.h>

DEFINE_LOG_CATEGORY_STATIC(LogAgentViewport, Log, All);

namespace
{
uint64 MonotonicNs()
{
    timespec TS{};
    clock_gettime(CLOCK_MONOTONIC, &TS);
    return uint64(TS.tv_sec) * 1000000000ULL + TS.tv_nsec;
}

// Linux x86-64, little endian. Header and pixels share a nonblocking file lock.
struct FFrameHeader
{
    uint64 Magic = 0x31574549565241ULL;
    uint64 Sequence = 0, Submitted = 0, Published = 0, Skipped = 0;
    uint32 Width = 0, Height = 0, Order = 0, Producer = 0;
    uint64 Publication = 0;
};
static_assert(sizeof(FFrameHeader) == 64);
struct FPendingFrame
{
    TUniquePtr<FRHIGPUTextureReadback> Copy;
    FFrameHeader Info;
    bool Pending = false;
};
}

class FAgentRenderViewport final : public IModuleInterface
{
    FDelegateHandle Hook, Tick;
    std::atomic<SWindow*> GameWindow{nullptr};
    int FD = -1;
    FString Path;
    uint8* Memory = nullptr;
    size_t Capacity = 0;
    FPendingFrame Slots[3];
    uint64 Sequence = 0, Skipped = 0, Published = 0, LastSequence = 0;
    int32 Every = 1;
    bool Pipeline = false, Audit = false, Immediate = false, Paced = false, Warned = false;

    void TrackWindow()
    {
        UGameViewportClient* Client = GEngine ? GEngine->GameViewport.Get() : nullptr;
        GameWindow.store(Client ? Client->GetWindow().Get() : nullptr);
    }

    bool Reserve(size_t Bytes)
    {
        if (Capacity >= Bytes) return true;
        if (posix_fallocate(FD, 0, Bytes) != 0) return false;
        void* New = mmap(nullptr, Bytes, PROT_READ | PROT_WRITE, MAP_SHARED, FD, 0);
        if (New == MAP_FAILED) return false;
        if (Memory) munmap(Memory, Capacity);
        Memory = static_cast<uint8*>(New);
        Capacity = Bytes;
        return true;
    }

    void Publish(FPendingFrame& S)
    {
        S.Pending = false;
        if (S.Info.Sequence <= LastSequence) { ++Skipped; return; }
        if (flock(FD, LOCK_EX | LOCK_NB) != 0) { ++Skipped; return; }
        auto& H = S.Info;
        const size_t Row = H.Width * 4;
        int32 Pitch = 0, Rows = 0;
        auto* Pixels = static_cast<const uint8*>(S.Copy->Lock(Pitch, &Rows));
        if (Pixels && Pitch >= int32(H.Width) && Rows >= int32(H.Height)
            && Reserve(sizeof(H) + Row * H.Height))
        {
            uint8* Out = Memory + sizeof(H);
            if (Pitch == int32(H.Width))
                FMemory::Memcpy(Out, Pixels, Row * H.Height);
            else
                for (uint32 Y = 0; Y < H.Height; ++Y)
                    FMemory::Memcpy(Out + Row * Y, Pixels + size_t(Pitch) * 4 * Y, Row);
            H.Skipped = Skipped;
            H.Publication = ++Published;
            LastSequence = H.Sequence;
            H.Published = MonotonicNs();
            FMemory::Memcpy(Memory, &H, sizeof(H));
        }
        else
        {
            ++Skipped;
            if (!Warned) UE_LOG(LogAgentViewport, Error, TEXT("Viewport mapping or GPU read failed"));
            Warned = true;
        }
        if (Pixels) S.Copy->Unlock();
        flock(FD, LOCK_UN);
    }

    void Present(SWindow& Window, ISlateViewportProvider& Provider)
    {
        if (&Window != GameWindow.load()) return;
        ++Sequence;
        auto& Cmd = FRHICommandListExecutor::GetImmediateCommandList();
        // Count complete work, including the GPU queue at each diagnostic boundary.
        if (Audit && Sequence <= 420 && Sequence % 60 == 0)
        {
            Cmd.SubmitAndBlockUntilGPUIdle();
            UE_LOG(LogAgentViewport, Display, TEXT("ARBoundary %llu %llu"), Sequence, MonotonicNs());
            for (auto& Slot : Slots)
                if (Slot.Pending) { Slot.Pending = false; ++Skipped; }
        }
        const uint64 Start = MonotonicNs();
        // Opt-in diagnostics alternate no copies, async, native sync, async, no copies and immediate.
        // The final three frames compare both readbacks from the very same back buffer.
        const uint64 Block = Audit ? Sequence / 60 : 2;
        const bool Sync = Audit && Block == 3;
        const bool Off = Audit && (Block == 0 || Block == 1 || Block == 5);
        const bool Verify = Audit && Sequence >= 420 && Sequence < 423;
        const bool Fresh = Audit ? Block == 6 : Immediate;
        // In audit mode block 2 retains the original queue for an in-process A/B.
        const bool Stream = Pipeline && !Fresh && (!Audit || Block == 4);
        FPendingFrame* Oldest = nullptr;
        for (auto& Slot : Slots)
            if (Slot.Pending && (!Oldest || Slot.Info.Sequence < Oldest->Info.Sequence))
                Oldest = &Slot;
        if (Oldest && Oldest->Copy->IsReady())
        {
            Publish(*Oldest);
            Oldest = nullptr;
        }

        if (!Off && (Sequence % Every == 0 || Verify))
        {
            FRHITexture* Tex = Provider.GetBackBufferResource();
            if (!Tex) return;
            const auto Size = Tex->GetDesc().Extent;
            const auto Format = Tex->GetFormat();
            if ((Format != PF_B8G8R8A8 && Format != PF_R8G8B8A8)
                || Size.X < 1 || Size.Y < 1 || Size.X > 4096 || Size.Y > 4096)
            {
                if (!Warned) UE_LOG(LogAgentViewport, Error, TEXT("Need an 8-bit BGRA/RGBA viewport, got %d %dx%d"), int32(Format), Size.X, Size.Y);
                Warned = true;
                return;
            }
            FPendingFrame* Available = nullptr;
            for (auto& Slot : Slots) if (!Slot.Pending) { Available = &Slot; break; }
            // Offscreen engines can submit frames far ahead of the GPU. Bound the
            // queue only on saturation. Windowed games prefer dropping a sample.
            if (!Sync && !Available && Paced && Oldest)
            {
                Cmd.SubmitAndBlockUntilGPUIdle();
                Publish(*Oldest);
                Available = Oldest;
            }
            if (!Sync && Available)
            {
                auto& S = *Available;
                auto& H = S.Info;
                const uint32 Order = Format == PF_B8G8R8A8 ? 1 : 2;
                if (!S.Copy || int32(H.Width) != Size.X || int32(H.Height) != Size.Y || H.Order != Order)
                    S.Copy = MakeUnique<FRHIGPUTextureReadback>(FName(TEXT("AgentViewport")));
                H.Width = Size.X;
                H.Height = Size.Y;
                H.Order = Order;
                H.Sequence = Sequence;
                H.Producer = getpid();
                H.Submitted = Start;
                S.Copy->ResetReady();
                S.Copy->EnqueueCopy(Cmd, Tex);
                S.Pending = true;
                if (!Fresh && (Paced || Stream))
                    Cmd.ImmediateFlush(EImmediateFlushType::DispatchToRHIThread);
                // Keep a single readback in flight. Submit N before waiting on the
                // fence for N-1, preserving GPU overlap without a device-wide idle.
                if (Stream && Oldest && Oldest != &S)
                {
                    Oldest->Copy->Wait(Cmd, Oldest->Copy->GetLastCopyGPUMask());
                    Publish(*Oldest);
                }
                if (Fresh)
                {
                    // Opt-in latency tradeoff for closed-loop controllers. Asynchronous capture waits only under offscreen saturation.
                    Cmd.SubmitAndBlockUntilGPUIdle();
                    Publish(S);
                }
            }
            else if (!Sync) ++Skipped;
            if (Sync || Verify)
            {
                TArray<FColor> Ref;
                FReadSurfaceDataFlags Flags(RCM_UNorm);
                Flags.SetLinearToGamma(false);
                Cmd.ReadSurfaceData(Tex, FIntRect(0, 0, Size.X, Size.Y), Ref, Flags);
                if (Verify && Available && Ref.Num() == Size.X * Size.Y)
                {
                    // Explicit wait only in the untimed diagnostic comparison.
                    Cmd.SubmitAndBlockUntilGPUIdle();
                    Publish(*Available);
                    int32 Worst = -1;
                    if (Memory && reinterpret_cast<FFrameHeader*>(Memory)->Sequence == Sequence)
                    {
                        Worst = 0;
                        for (int32 I = 0; I < Ref.Num(); ++I)
                        {
                            const uint8* P = Memory + sizeof(FFrameHeader) + I * 4;
                            const int32 B = Format == PF_B8G8R8A8 ? 0 : 2;
                            Worst = FMath::Max(Worst, FMath::Abs(int32(P[2-B]) - Ref[I].R));
                            Worst = FMath::Max(Worst, FMath::Abs(int32(P[1]) - Ref[I].G));
                            Worst = FMath::Max(Worst, FMath::Abs(int32(P[B]) - Ref[I].B));
                            Worst = FMath::Max(Worst, FMath::Abs(int32(P[3]) - Ref[I].A));
                        }
                    }
                    UE_LOG(LogAgentViewport, Display, TEXT("ARVerify frame=%llu max=%d"), Sequence, Worst);
                }
            }
        }
        if (Audit && Sequence <= 425)
            UE_LOG(LogAgentViewport, Display, TEXT("ARProbe %llu %llu %llu %llu %llu"), Sequence, Start, MonotonicNs()-Start, Published, Skipped);
    }

public:
    void StartupModule() override
    {
        if (!FParse::Param(FCommandLine::Get(), TEXT("ARViewport")) || GIsEditor
            || !FSlateApplication::IsInitialized() || !FSlateApplication::Get().GetRenderer()) return;
        FParse::Value(FCommandLine::Get(), TEXT("ARViewportEvery="), Every);
        Every = FMath::Clamp(Every, 1, 600);
        Audit = FParse::Param(FCommandLine::Get(), TEXT("ARViewportAudit"));
        Pipeline = FParse::Param(FCommandLine::Get(), TEXT("ARViewportPipelined"));
        Immediate = FParse::Param(FCommandLine::Get(), TEXT("ARViewportImmediate"));
        Paced = FParse::Param(FCommandLine::Get(), TEXT("RenderOffscreen"))
             && !FParse::Param(FCommandLine::Get(), TEXT("ARViewportNoPace"));
        Path = FString::Printf(TEXT("/dev/shm/ar_view_%d"), int32(getpid()));
        FD = open(TCHAR_TO_UTF8(*Path), O_CREAT | O_EXCL | O_CLOEXEC | O_RDWR | O_NOFOLLOW, 0600);
        if (FD < 0) { UE_LOG(LogAgentViewport, Error, TEXT("Cannot create %s"), *Path); return; }
        Tick = FCoreDelegates::OnEndFrame.AddRaw(this, &FAgentRenderViewport::TrackWindow);
        Hook = FSlateApplication::Get().GetRenderer()->OnBackBufferReadyToPresent().AddRaw(this, &FAgentRenderViewport::Present);
        UE_LOG(LogAgentViewport, Display, TEXT("Enabled %s, every=%d"), *Path, Every);
    }

    void ShutdownModule() override
    {
        if (FD < 0) return;
        FCoreDelegates::OnEndFrame.Remove(Tick);
        if (FSlateApplication::IsInitialized() && FSlateApplication::Get().GetRenderer())
            FSlateApplication::Get().GetRenderer()->OnBackBufferReadyToPresent().Remove(Hook);
        FlushRenderingCommands();
        for (auto& S : Slots) S.Copy.Reset();
        if (Memory) munmap(Memory, Capacity);
        close(FD);
        unlink(TCHAR_TO_UTF8(*Path));
    }
};
IMPLEMENT_MODULE(FAgentRenderViewport, AgentRenderViewport)
