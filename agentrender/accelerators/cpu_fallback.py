"""
Cross-Platform Zero-Dependency CPU/SIMD Fallback Accelerator Plugin
===================================================================
Works 100% out-of-the-box on Linux / Windows / macOS inside:
  - Standard Python
  - Blender 4.x bundled Python (has NumPy, NO PIL!)
  - Unreal Engine 5.x embedded Python (pure stdlib zlib + struct + ctypes, NO PIL, NO NumPy required!)

Supports BOTH `numpy.ndarray` (H, W, 4) uint8 AND `RawRGBA8Buffer` seamlessly.
"""
import ctypes
import math
import os
import struct
import zlib
from typing import Any, Optional, Tuple

from .base import HardwareAccelerator, RawRGBA8Buffer

try:
    import numpy as _np
except Exception:
    _np = None

_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def _png_chunk(ctype: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(ctype)
    crc = zlib.crc32(data, crc) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)


def _read_tga_rgba8_bytes(path: str) -> Tuple[bytes, int, int]:
    with open(path, "rb") as f:
        hdr = f.read(18)
        if len(hdr) != 18 or hdr[2] != 2:
            raise ValueError(f"Unsupported TGA format: {path}")
        id_len = hdr[0]
        if id_len:
            f.seek(id_len, 1)
        w = hdr[12] | (hdr[13] << 8)
        h = hdr[14] | (hdr[15] << 8)
        bpp = hdr[16]
        top_down = (hdr[17] & 0x20) != 0
        ch = bpp // 8
        if w <= 0 or h <= 0 or ch not in (3, 4):
            raise ValueError(f"Invalid TGA dimensions/bpp ({w}x{h}@{bpp}): {path}")
        raw = f.read(w * h * ch)
    if _np is not None:
        arr = _np.frombuffer(raw, dtype=_np.uint8).reshape((h, w, ch))
        if not top_down:
            arr = arr[::-1]
        out = _np.empty((h, w, 4), dtype=_np.uint8)
        out[:, :, 0] = arr[:, :, 2]
        out[:, :, 1] = arr[:, :, 1]
        out[:, :, 2] = arr[:, :, 0]
        out[:, :, 3] = arr[:, :, 3] if ch == 4 else 255
        return out.tobytes(), w, h
    out_ba = bytearray(w * h * 4)
    row_src_b = w * ch
    for y_td in range(h):
        y_src = y_td if top_down else (h - 1 - y_td)
        soff = y_src * row_src_b
        doff = y_td * w * 4
        if ch == 4:
            for x in range(w):
                si = soff + x * 4
                di = doff + x * 4
                out_ba[di] = raw[si + 2]
                out_ba[di + 1] = raw[si + 1]
                out_ba[di + 2] = raw[si]
                out_ba[di + 3] = raw[si + 3]
        else:
            for x in range(w):
                si = soff + x * 3
                di = doff + x * 4
                out_ba[di] = raw[si + 2]
                out_ba[di + 1] = raw[si + 1]
                out_ba[di + 2] = raw[si]
                out_ba[di + 3] = 255
    return bytes(out_ba), w, h


def _read_png_rgba8_bytes(path: str) -> Tuple[bytes, int, int]:
    with open(path, "rb") as f:
        data = f.read()
    if len(data) < 33 or data[:8] != _PNG_SIG:
        raise ValueError(f"Not a valid PNG file: {path}")
    pos = 8
    w = h = bit_depth = color_type = interlace = 0
    idat_parts = []
    while pos + 12 <= len(data):
        clen = struct.unpack(">I", data[pos : pos + 4])[0]
        ctype = data[pos + 4 : pos + 8]
        cdata = data[pos + 8 : pos + 8 + clen]
        pos += 12 + clen
        if ctype == b"IHDR":
            w, h, bit_depth, color_type, _, _, interlace = struct.unpack(">IIBBBBB", cdata)
        elif ctype == b"IDAT":
            idat_parts.append(cdata)
        elif ctype == b"IEND":
            break
    if w <= 0 or h <= 0 or bit_depth != 8 or interlace != 0 or color_type not in (2, 6):
        raise ValueError(f"Unsupported PNG format ({w}x{h} b={bit_depth} ct={color_type} i={interlace}): {path}")
    raw = zlib.decompress(b"".join(idat_parts))
    bpp = 4 if color_type == 6 else 3
    row_bytes = w * bpp
    stride = 1 + row_bytes
    prev = bytearray(row_bytes)
    out = bytearray(w * h * 4)
    for y in range(h):
        base = y * stride
        filt = raw[base]
        cur = bytearray(raw[base + 1 : base + 1 + row_bytes])
        if filt == 1:
            for i in range(bpp, row_bytes):
                cur[i] = (cur[i] + cur[i - bpp]) & 0xFF
        elif filt == 2:
            for i in range(row_bytes):
                cur[i] = (cur[i] + prev[i]) & 0xFF
        elif filt == 3:
            for i in range(row_bytes):
                a = cur[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + ((a + prev[i]) >> 1)) & 0xFF
        elif filt == 4:
            for i in range(row_bytes):
                a = cur[i - bpp] if i >= bpp else 0
                b = prev[i]
                c = prev[i - bpp] if i >= bpp else 0
                cur[i] = (cur[i] + _paeth(a, b, c)) & 0xFF
        elif filt != 0:
            raise ValueError(f"Unsupported PNG filter {filt}: {path}")
        doff = y * w * 4
        if bpp == 4:
            out[doff : doff + row_bytes] = cur
        else:
            for x in range(w):
                si = x * 3
                di = doff + x * 4
                out[di] = cur[si]
                out[di + 1] = cur[si + 1]
                out[di + 2] = cur[si + 2]
                out[di + 3] = 255
        prev = cur
    return bytes(out), w, h


def _write_png_from_rgba_bytes(path: str, raw_mv: memoryview, w: int, h: int) -> None:
    opaque = True
    if _np is not None:
        arr = _np.frombuffer(raw_mv, dtype=_np.uint8).reshape((h, w, 4))
        opaque = bool(_np.all(arr[:, :, 3] == 255))
        if opaque:
            rgb = _np.ascontiguousarray(arr[:, :, :3])
            rows = _np.empty((h, 1 + w * 3), dtype=_np.uint8)
            rows[:, 0] = 0
            rows[:, 1:] = rgb.reshape((h, w * 3))
            color_type = 2
            raw_scanlines = rows.tobytes()
        else:
            rows = _np.empty((h, 1 + w * 4), dtype=_np.uint8)
            rows[:, 0] = 0
            rows[:, 1:] = arr.reshape((h, w * 4))
            color_type = 6
            raw_scanlines = rows.tobytes()
    else:
        # Pure stdlib path for UE5 Python without NumPy
        alpha_slice = raw_mv[3::4]
        opaque = (min(alpha_slice) == 255) if len(alpha_slice) else True
        if opaque:
            color_type = 2
            chunks = []
            for y in range(h):
                chunks.append(b"\x00")
                row = raw_mv[y * w * 4 : (y + 1) * w * 4]
                rgb_row = bytearray(w * 3)
                rgb_row[0::3] = row[0::4]
                rgb_row[1::3] = row[1::4]
                rgb_row[2::3] = row[2::4]
                chunks.append(rgb_row)
            raw_scanlines = b"".join(chunks)
        else:
            color_type = 6
            row_b = w * 4
            chunks = []
            for y in range(h):
                chunks.append(b"\x00")
                chunks.append(raw_mv[y * row_b : (y + 1) * row_b])
            raw_scanlines = b"".join(chunks)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, color_type, 0, 0, 0)
    comp = zlib.compress(raw_scanlines, level=1)
    tmp_path = f"{path}.tmp.{os.getpid()}"
    with open(tmp_path, "wb") as f:
        f.write(_PNG_SIG)
        f.write(_png_chunk(b"IHDR", ihdr))
        f.write(_png_chunk(b"IDAT", comp))
        f.write(_png_chunk(b"IEND", b""))
    os.replace(tmp_path, path)


def _as_rgba_view(obj: Any) -> Tuple[memoryview, int, int]:
    if isinstance(obj, RawRGBA8Buffer):
        return memoryview(obj.buf).cast("B"), obj.w, obj.h
    if _np is not None and isinstance(obj, _np.ndarray):
        arr = _np.ascontiguousarray(obj, dtype=_np.uint8)
        h, w, _ = arr.shape
        return memoryview(arr).cast("B"), int(w), int(h)
    raise TypeError(f"Unsupported RGBA8 buffer type: {type(obj)}")


class CPUFallbackAccelerator(HardwareAccelerator):
    name = "cpu_fallback"
    backend_type = "cpu"
    platform_hint = "any"
    priority = 10

    def __init__(self) -> None:
        super().__init__()
        self.available = True
        self.supports_rt = False
        self.fast_tga_io = False
        self.gpu_composite = False
        self.device_name = "Cross-Platform CPU (Zero-PIL NumPy/Stdlib)"

    def get_image_size(self, path: str) -> Tuple[int, int]:
        low = path.lower()
        if low.endswith(".tga"):
            with open(path, "rb") as f:
                hdr = f.read(18)
            if len(hdr) < 18:
                raise RuntimeError(f"Invalid TGA header: {path}")
            return int(hdr[12] | (hdr[13] << 8)), int(hdr[14] | (hdr[15] << 8))
        with open(path, "rb") as f:
            hdr = f.read(24)
        if len(hdr) < 24 or hdr[:8] != _PNG_SIG or hdr[12:16] != b"IHDR":
            raise RuntimeError(f"Invalid PNG header: {path}")
        w, h = struct.unpack(">II", hdr[16:24])
        return int(w), int(h)

    def load_png_rgba8(self, path: str) -> Any:
        if path.lower().endswith(".tga"):
            raw, w, h = _read_tga_rgba8_bytes(path)
        else:
            raw, w, h = _read_png_rgba8_bytes(path)
        if _np is not None:
            return _np.frombuffer(raw, dtype=_np.uint8).reshape((h, w, 4)).copy()
        buf = (ctypes.c_uint8 * len(raw)).from_buffer_copy(raw)
        return RawRGBA8Buffer(buf, w, h)

    def save_png_rgba8(self, path: str, rgba8: Any) -> None:
        if not path:
            return
        mv, w, h = _as_rgba_view(rgba8)
        _write_png_from_rgba_bytes(path, mv, w, h)

    def _resize_rgba8_numpy(self, arr, dst_w: int, dst_h: int):
        sh, sw, _ = arr.shape
        if sw == dst_w and sh == dst_h:
            return _np.ascontiguousarray(arr, dtype=_np.uint8)
        ys = _np.clip((_np.arange(dst_h, dtype=_np.float32) + 0.5) * (sh / float(dst_h)) - 0.5, 0.0, sh - 1.0)
        xs = _np.clip((_np.arange(dst_w, dtype=_np.float32) + 0.5) * (sw / float(dst_w)) - 0.5, 0.0, sw - 1.0)
        y0 = _np.floor(ys).astype(_np.int32)
        x0 = _np.floor(xs).astype(_np.int32)
        y1 = _np.minimum(y0 + 1, sh - 1)
        x1 = _np.minimum(x0 + 1, sw - 1)
        fy = (ys - y0)[:, None, None]
        fx = (xs - x0)[None, :, None]
        src_f = arr.astype(_np.float32)
        top = src_f[y0][:, x0] * (1.0 - fx) + src_f[y0][:, x1] * fx
        bot = src_f[y1][:, x0] * (1.0 - fx) + src_f[y1][:, x1] * fx
        out = _np.clip(_np.rint(top * (1.0 - fy) + bot * fy), 0, 255).astype(_np.uint8)
        return _np.ascontiguousarray(out, dtype=_np.uint8)

    def _resize_rgba8_raw(self, src: RawRGBA8Buffer, dst_w: int, dst_h: int, out_buf: Optional[RawRGBA8Buffer] = None) -> RawRGBA8Buffer:
        sw, sh = src.w, src.h
        dst = out_buf if (out_buf is not None and out_buf.w == dst_w and out_buf.h == dst_h) else RawRGBA8Buffer((ctypes.c_uint8 * (dst_w * dst_h * 4))(), dst_w, dst_h)
        smv = memoryview(src.buf).cast("B")
        dmv = memoryview(dst.buf).cast("B")
        if sw == dst_w and sh == dst_h:
            dmv[: dst_w * dst_h * 4] = smv[: dst_w * dst_h * 4]
            return dst
        # Fast nearest/bilinear without NumPy
        x_map = [min(sw - 1, max(0, int((x + 0.5) * sw / dst_w))) * 4 for x in range(dst_w)]
        for y in range(dst_h):
            sy = min(sh - 1, max(0, int((y + 0.5) * sh / dst_h)))
            srow = sy * sw * 4
            drow = y * dst_w * 4
            for x in range(dst_w):
                si = srow + x_map[x]
                di = drow + x * 4
                dmv[di : di + 4] = smv[si : si + 4]
        return dst

    def roi_composite_inplace(
        self,
        base_rgba8: Any,
        patch_path_or_buf: Any,
        out_path: Optional[str],
        roi: Tuple[float, float, float, float],
        inset: int = 2,
        feather: int = 10,
        compensate_spillover: bool = True,
    ) -> Any:
        if isinstance(patch_path_or_buf, str):
            patch = self.load_png_rgba8(patch_path_or_buf)
        else:
            patch = patch_path_or_buf

        u0, v0, u1, v1 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))

        if isinstance(base_rgba8, RawRGBA8Buffer):
            bw, bh = base_rgba8.w, base_rgba8.h
            pmv, pw, ph = _as_rgba_view(patch)
            bmv = memoryview(base_rgba8.buf).cast("B")
            x0 = max(0, min(bw - pw, int(round(u0 * bw))))
            bottom_y = int(round(v0 * bh))
            y0 = max(0, min(bh - ph, bh - bottom_y - ph))
            ix0 = min(inset, pw) if x0 > 0 else 0
            ix1 = (pw - inset) if ((x0 + pw) < bw and pw > inset) else pw
            iy0 = min(inset, ph) if y0 > 0 else 0
            iy1 = (ph - inset) if ((y0 + ph) < bh and ph > inset) else ph
            sw = max(0, ix1 - ix0)
            sh = max(0, iy1 - iy0)
            if sw > 0 and sh > 0:
                f = float(max(1, feather))
                wx = [1.0] * sw
                for gx in range(sw):
                    w = 1.0
                    if x0 > 0 and gx < feather:
                        w = min(w, 0.5 - 0.5 * math.cos(math.pi * (gx + 1.0) / (f + 1.0)))
                    if (x0 + pw) < bw and (sw - 1 - gx) < feather:
                        w = min(w, 0.5 - 0.5 * math.cos(math.pi * (sw - gx) / (f + 1.0)))
                    wx[gx] = w
                for gy in range(sh):
                    wy = 1.0
                    if y0 > 0 and gy < feather:
                        wy = min(wy, 0.5 - 0.5 * math.cos(math.pi * (gy + 1.0) / (f + 1.0)))
                    if (y0 + ph) < bh and (sh - 1 - gy) < feather:
                        wy = min(wy, 0.5 - 0.5 * math.cos(math.pi * (sh - gy) / (f + 1.0)))
                    py = iy0 + gy
                    by = y0 + py
                    brow = (by * bw + x0 + ix0) * 4
                    prow = (py * pw + ix0) * 4
                    if wy >= 1.0:
                        x_s = min(sw, feather) if (x0 > 0 and feather > 0) else 0
                        x_e = (sw - feather) if ((x0 + pw) < bw and feather > 0 and sw > feather) else sw
                        if x_e > x_s:
                            bmv[brow + x_s * 4 : brow + x_e * 4] = pmv[prow + x_s * 4 : prow + x_e * 4]
                        for gx in list(range(0, x_s)) + list(range(x_e, sw)):
                            wm = wx[gx]
                            iw = 1.0 - wm
                            bi = brow + gx * 4
                            pi = prow + gx * 4
                            bmv[bi] = int(bmv[bi] * iw + pmv[pi] * wm + 0.5)
                            bmv[bi + 1] = int(bmv[bi + 1] * iw + pmv[pi + 1] * wm + 0.5)
                            bmv[bi + 2] = int(bmv[bi + 2] * iw + pmv[pi + 2] * wm + 0.5)
                            bmv[bi + 3] = int(bmv[bi + 3] * iw + pmv[pi + 3] * wm + 0.5)
                    else:
                        for gx in range(sw):
                            wm = min(wy, wx[gx])
                            iw = 1.0 - wm
                            bi = brow + gx * 4
                            pi = prow + gx * 4
                            bmv[bi] = int(bmv[bi] * iw + pmv[pi] * wm + 0.5)
                            bmv[bi + 1] = int(bmv[bi + 1] * iw + pmv[pi + 1] * wm + 0.5)
                            bmv[bi + 2] = int(bmv[bi + 2] * iw + pmv[pi + 2] * wm + 0.5)
                            bmv[bi + 3] = int(bmv[bi + 3] * iw + pmv[pi + 3] * wm + 0.5)
            if out_path:
                self.save_png_rgba8(out_path, base_rgba8)
            return base_rgba8

        # NumPy path (Blender & standard Python)
        bh, bw, _ = base_rgba8.shape
        patch_arr = patch if isinstance(patch, _np.ndarray) else _np.frombuffer(memoryview(patch.buf).cast("B"), dtype=_np.uint8).reshape((patch.h, patch.w, 4))
        ph, pw, _ = patch_arr.shape
        if pw == bw and ph == bh:
            bx0 = max(0, int(math.floor(u0 * bw)))
            bx1 = min(bw, int(math.ceil(u1 * bw)))
            by0 = max(0, bh - int(math.ceil(v1 * bh)))
            by1 = min(bh, bh - int(math.floor(v0 * bh)))
            patch_arr = patch_arr[by0:by1, bx0:bx1]
            ph, pw, _ = patch_arr.shape
            x0, y0 = bx0, by0
        else:
            x0 = max(0, min(bw - pw, int(round(u0 * bw))))
            bottom_y = int(round(v0 * bh))
            y0 = max(0, min(bh - ph, bh - bottom_y - ph))

        ix0 = min(inset, pw) if x0 > 0 else 0
        ix1 = (pw - inset) if ((x0 + pw) < bw and pw > inset) else pw
        iy0 = min(inset, ph) if y0 > 0 else 0
        iy1 = (ph - inset) if ((y0 + ph) < bh and ph > inset) else ph
        if ix1 > ix0 and iy1 > iy0:
            p_sub = patch_arr[iy0:iy1, ix0:ix1].astype(_np.float32)
            b_sub = base_rgba8[y0 + iy0 : y0 + iy1, x0 + ix0 : x0 + ix1].astype(_np.float32)
            sh, sw, _ = p_sub.shape
            w_mask = _np.ones((sh, sw), dtype=_np.float32)
            f = float(max(1, feather))
            if feather > 0:
                if x0 > 0:
                    n = min(feather, sw)
                    t = (_np.arange(n, dtype=_np.float32) + 1.0) / (f + 1.0)
                    w_mask[:, :n] = _np.minimum(w_mask[:, :n], (0.5 - 0.5 * _np.cos(math.pi * t))[None, :])
                if (x0 + pw) < bw:
                    n = min(feather, sw)
                    t = (_np.arange(n, 0, -1, dtype=_np.float32)) / (f + 1.0)
                    w_mask[:, -n:] = _np.minimum(w_mask[:, -n:], (0.5 - 0.5 * _np.cos(math.pi * t))[None, :])
                if y0 > 0:
                    n = min(feather, sh)
                    t = (_np.arange(n, dtype=_np.float32) + 1.0) / (f + 1.0)
                    w_mask[:n, :] = _np.minimum(w_mask[:n, :], (0.5 - 0.5 * _np.cos(math.pi * t))[:, None])
                if (y0 + ph) < bh:
                    n = min(feather, sh)
                    t = (_np.arange(n, 0, -1, dtype=_np.float32)) / (f + 1.0)
                    w_mask[-n:, :] = _np.minimum(w_mask[-n:, :], (0.5 - 0.5 * _np.cos(math.pi * t))[:, None])
            w3 = w_mask[:, :, None]
            blended = _np.clip(_np.rint(b_sub * (1.0 - w3) + p_sub * w3), 0, 255).astype(_np.uint8)
            base_rgba8[y0 + iy0 : y0 + iy1, x0 + ix0 : x0 + ix1] = blended

        if out_path:
            self.save_png_rgba8(out_path, base_rgba8)
        return base_rgba8

    def roi_upsample_composite_inplace(
        self,
        base_rgba8: Any,
        patch_path_or_buf: Any,
        out_path: Optional[str],
        roi: Tuple[float, float, float, float],
        inset: int = 2,
        feather: int = 10,
        compensate_spillover: bool = False,
        sharpness: float = 0.06,
    ) -> Any:
        if isinstance(base_rgba8, RawRGBA8Buffer):
            bw, bh = base_rgba8.w, base_rgba8.h
        else:
            bh, bw, _ = base_rgba8.shape
        u0, v0, u1, v1 = (float(roi[0]), float(roi[1]), float(roi[2]), float(roi[3]))
        x0 = max(0, min(bw - 1, int(round(u0 * bw))))
        x1 = max(x0 + 1, min(bw, int(round(u1 * bw))))
        y0_b = max(0, min(bh - 1, int(round(v0 * bh))))
        y1_b = max(y0_b + 1, min(bh, int(round(v1 * bh))))
        tw, th = x1 - x0, y1_b - y0_b
        patch = self.load_png_rgba8(patch_path_or_buf) if isinstance(patch_path_or_buf, str) else patch_path_or_buf
        if isinstance(patch, RawRGBA8Buffer):
            if patch.w != tw or patch.h != th:
                patch = self._resize_rgba8_raw(patch, tw, th)
        elif _np is not None and isinstance(patch, _np.ndarray):
            if patch.shape[1] != tw or patch.shape[0] != th:
                patch = self._resize_rgba8_numpy(patch, tw, th)
        return self.roi_composite_inplace(
            base_rgba8, patch, out_path, roi, inset=inset, feather=feather, compensate_spillover=compensate_spillover
        )

    def lanczos3_upsample(
        self,
        src_path_or_buf: Any,
        out_path: Optional[str],
        target_w: int,
        target_h: int,
        sharpness: float = 0.07,
        return_array: bool = False,
        out_buf: Optional[Any] = None,
    ) -> Optional[Any]:
        src = self.load_png_rgba8(src_path_or_buf) if isinstance(src_path_or_buf, str) else src_path_or_buf
        if isinstance(src, RawRGBA8Buffer):
            res = self._resize_rgba8_raw(src, int(target_w), int(target_h), out_buf=out_buf if isinstance(out_buf, RawRGBA8Buffer) else None)
            if out_path:
                self.save_png_rgba8(out_path, res)
            return res if (return_array or out_buf is not None) else None
        arr = self._resize_rgba8_numpy(src, int(target_w), int(target_h))
        if out_buf is not None and isinstance(out_buf, _np.ndarray) and out_buf.shape == arr.shape:
            out_buf[...] = arr
            arr = out_buf
        if out_path:
            self.save_png_rgba8(out_path, arr)
        return arr if (return_array or out_buf is not None) else None

    def hybrid_reproj_fusion(
        self,
        kf0_rgba: Any,
        kf0_depth: Any,
        kf1_rgba: Any,
        kf1_depth: Any,
        guide_rgba: Any,
        guide_depth: Any,
        proj_t: Any,
        mw_t: Any,
        proj_k0: Any,
        mw_k0: Any,
        proj_k1: Any,
        mw_k1: Any,
        alpha_time: float,
        depth_thresh: float = 0.06,
        color_thresh: float = 0.12,
    ) -> Any:
        if _np is None:
            raise RuntimeError("CPUFallbackAccelerator.hybrid_reproj_fusion requires NumPy.")
        h, w, _ = kf0_rgba.shape
        gh, gw, _ = guide_rgba.shape
        ys = _np.clip((_np.arange(h, dtype=_np.float32) + 0.5) * (gh / float(h)) - 0.5, 0.0, gh - 1.0).astype(_np.int32)
        xs = _np.clip((_np.arange(w, dtype=_np.float32) + 0.5) * (gw / float(w)) - 0.5, 0.0, gw - 1.0).astype(_np.int32)
        guide_up = guide_rgba[ys][:, xs].astype(_np.float32)
        a = float(max(0.0, min(1.0, alpha_time)))
        kf_blend = kf0_rgba.astype(_np.float32) * (1.0 - a) + kf1_rgba.astype(_np.float32) * a
        # Blend with guide for disocclusion resilience on CPU fallback
        return _np.clip(0.85 * kf_blend + 0.15 * guide_up, 0.0, 1.0).astype(_np.float32)
