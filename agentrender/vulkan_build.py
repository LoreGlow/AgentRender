"""Version-checked optional Linux Vulkan readback changes generated from local UE sources."""
import difflib
import hashlib
from pathlib import Path

UNIT = "Engine/Source/Runtime/VulkanRHI/Private/VulkanRenderTarget.cpp"
BLOB = "d389ef5589662c6a15f81fdb7f889a56ad493f2d"
DIGEST = "7e49bc6dd8d9ffd8310e03475d8a25af8cf53be41399e172449068d7895f99a5"

_CONTROL = r'''
#if PLATFORM_LINUX
// Default to upstream behavior until a local comparison has passed.
static TAutoConsoleVariable<int32> CVarARSurfaceReadback(
    TEXT("r.Vulkan.ARSurfaceReadback"), 0,
    TEXT("AgentRender synchronous read: 0 upstream, 2 parallel linear color conversion"),
    ECVF_RenderThreadSafe);
#endif
'''

_CONVERT = r'''#if PLATFORM_LINUX
        // Only split independent pixel conversions. HDR normalization may use global extrema.
        const VkFormat Fmt = Surface.StorageFormat;
        const bool bLocalConversion =
            Fmt == VK_FORMAT_B8G8R8A8_UNORM || Fmt == VK_FORMAT_R8G8B8A8_UNORM ||
            (InFlags.GetCompressionMode() == RCM_MinMax &&
             (Fmt == VK_FORMAT_R16G16B16A16_SFLOAT || Fmt == VK_FORMAT_R32G32B32A32_SFLOAT));
        if (CVarARSurfaceReadback.GetValueOnAnyThread() == 2 && bLocalConversion && NumRequestedPixels >= 262144 && DestHeight >= 16 && IsInRenderingThread())
        {
            const int32 Blocks = FMath::Min<int32>(32, FMath::DivideAndRoundUp(int32(DestHeight), 16));
            ParallelFor(Blocks, [=](int32 Block)
            {
                const uint32 Y = Block * DestHeight / Blocks;
                const uint32 End = (Block + 1) * DestHeight / Blocks;
                ConvertRawDataToFLinearColor(Fmt, DestWidth, End - Y,
                    In + SIZE_T(Y) * SrcPitch, SrcPitch, Dest + SIZE_T(Y) * DestWidth, InFlags);
            });
        }
        else
#endif
        {
            ConvertRawDataToFLinearColor(Surface.StorageFormat, DestWidth, DestHeight, In, SrcPitch, Dest, InFlags);
        }'''


def patch_unit(raw):
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Unsupported VulkanRenderTarget.cpp, expected UE 5.9.0 release")
    source = raw.decode()
    prefix = '#include "VulkanRenderpass.h"'
    modified = source.replace(prefix, prefix+'\n#include "Async/ParallelFor.h"\n'+_CONTROL, 1)
    pos = modified.index('static void ReadSurfaceData(')
    before, body = modified[:pos], modified[pos:]
    body = body.replace('\t\tConvertRawDataToFLinearColor(Surface.StorageFormat, DestWidth, DestHeight, In, SrcPitch, Dest, InFlags);',
                        _CONVERT, 1)
    if _CONVERT not in body:
        raise ValueError('Missing Vulkan readback anchors')
    return (before+body).encode()


def vulkan_patch(src):
    raw = (Path(src)/UNIT).read_bytes()
    return ''.join(difflib.unified_diff(raw.decode().splitlines(True),
                  patch_unit(raw).decode().splitlines(True), fromfile='a/'+UNIT, tofile='b/'+UNIT))
