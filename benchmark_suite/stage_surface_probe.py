"""Create a local-only UE benchmark plugin copy. Do not install in an application."""
import argparse
from pathlib import Path
import shutil

DECL = r"""    UFUNCTION(BlueprintCallable, Category = "AgentRender")
    static bool ReadNativeRegion(UTextureRenderTarget2D* Target, int32 X, int32 Y,
        int32 Width, int32 Height, bool bLinear, int64 Ptr, int32 Capacity);

"""
IMPL = r"""
bool UAgentRenderBPLibrary::ReadNativeRegion(UTextureRenderTarget2D* Target,
    int32 X, int32 Y, int32 Width, int32 Height, bool bLinear, int64 Ptr, int32 Capacity)
{
    if (!Target || !IsInGameThread() || Ptr == 0 || X < 0 || Y < 0 || Width < 1 || Height < 1 ||
        Width > Target->SizeX - X || Height > Target->SizeY - Y) { return false; }
    const int64 Bytes = int64(Width) * Height * (bLinear ? sizeof(FLinearColor) : sizeof(FColor));
    if (Bytes > Capacity) { return false; }
    FTextureRenderTargetResource* Resource = Target->GameThread_GetRenderTargetResource();
    if (!Resource) { return false; }
    FReadSurfaceDataFlags Flags(RCM_MinMax);
    Flags.SetLinearToGamma(false);
    FIntRect Rect(X, Y, X + Width, Y + Height);
    bool bOk = false;
    if (bLinear)
    {
        TArray<FLinearColor> Colors;
        bOk = Resource->ReadLinearColorPixels(Colors, Flags, Rect) && Colors.Num() == Width * Height;
        if (bOk) { FMemory::Memcpy(reinterpret_cast<void*>(Ptr), Colors.GetData(), Bytes); }
    }
    else
    {
        TArray<FColor> Colors;
        bOk = Resource->ReadPixels(Colors, Flags, Rect) && Colors.Num() == Width * Height;
        if (bOk) { FMemory::Memcpy(reinterpret_cast<void*>(Ptr), Colors.GetData(), Bytes); }
    }
    return bOk;
}
"""


def stage(source, out):
    source, out = source.resolve(strict=True), out.resolve()
    if source in out.parents:
        raise ValueError("Use a separate temporary directory")
    shutil.copytree(source, out, ignore=shutil.ignore_patterns("Binaries", "Intermediate", "Saved"))
    module = out/"AgentRenderUE5/Source/AgentRenderUE5"
    h = module/"Public/AgentRenderBPLibrary.h"
    cpp = module/"Private/AgentRenderBPLibrary.cpp"
    text = h.read_text()
    if "public:\n" not in text or "ReadNativeRegion" in text:
        raise ValueError("Unsupported plugin")
    h.write_text(text.replace("public:\n", "public:\n"+DECL, 1))
    cpp.write_text(cpp.read_text()+IMPL)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("output", type=Path)
    stage(Path(__file__).resolve().parents[1]/"ue5_plugin", ap.parse_args().output)
