"""Real native image checks; run with GPU access after building the CUDA library."""
import numpy as np
import pytest
from PIL import Image

from agentrender.nvidia_bridge import NvidiaNativeAccelerator


@pytest.fixture(scope="module")
def native():
    backend = NvidiaNativeAccelerator()
    if not backend.available:
        pytest.skip(backend.unavailable_reason)
    return backend


@pytest.mark.parametrize("compression", [0, 1])
def test_png_preserves_straight_alpha_and_hidden_rgb(native, tmp_path, monkeypatch, compression):
    monkeypatch.setenv("AR_CUDA_PNG_COMPRESSION", str(compression))
    rng = np.random.default_rng(7)
    rgba = rng.integers(0, 256, (31, 47, 4), dtype=np.uint8)
    rgba[0, :, 3] = 0
    path = str(tmp_path / "roundtrip.png")
    native.save_png_rgba8(path, rgba)
    np.testing.assert_array_equal(np.asarray(Image.open(path).convert("RGBA")), rgba)
    np.testing.assert_array_equal(native.load_png_rgba8(path), rgba)


@pytest.mark.parametrize("full_frame", [False, True])
def test_roi_uses_bottom_origin_and_preserves_outside(native, tmp_path, full_frame):
    base = np.zeros((32, 40, 4), np.uint8)
    base[:, :, 0] = 180
    base[:, :, 3] = 128
    patch = np.full((8, 10, 4), [20, 100, 220, 64], dtype=np.uint8)
    # ROI x=[10,20), bottom y=[8,16) -> top-down image y=[16,24).
    path = str(tmp_path / "patch.png")
    if full_frame:
        full = np.zeros_like(base)
        full[16:24, 10:20] = patch
        Image.fromarray(full).save(path)
    else:
        Image.fromarray(patch).save(path)
    out = native.roi_composite_inplace(base.copy(), path, None, (.25, .25, .5, .5), inset=0, feather=0)
    expected = base.copy()
    expected[16:24, 10:20] = patch
    np.testing.assert_array_equal(out, expected)


def test_feather_interpolates_premultiplied_alpha(native, tmp_path):
    base = np.full((12, 12, 4), [255, 0, 0, 255], np.uint8)
    patch = np.full((6, 6, 4), [0, 0, 255, 0], np.uint8)
    path = str(tmp_path / "transparent.png")
    Image.fromarray(patch).save(path)
    out = native.roi_composite_inplace(base.copy(), path, None, (.25, .25, .75, .75), inset=0, feather=2)
    # At the first interior edge cosine weight is 1/4; transparent blue must not contaminate red.
    np.testing.assert_array_equal(out[3, 3], [255, 0, 0, 191])
    np.testing.assert_array_equal(out[0], base[0])


@pytest.mark.parametrize("roi", [(0, 0, 0, 1), (0, float("nan"), 1, 1), (-1, 0, 1, 1)])
def test_invalid_roi_cannot_mutate_base(native, tmp_path, roi):
    arr = np.zeros((4, 4, 4), np.uint8)
    path = str(tmp_path / "patch.png")
    Image.fromarray(arr).save(path)
    with pytest.raises(ValueError):
        native.roi_composite_inplace(arr, path, None, roi)
    assert not arr.any()


def test_truncated_image_is_a_python_error(native, tmp_path):
    path = tmp_path / "bad.png"
    path.write_bytes(b"\x89PNG\r\n\x1a\n")
    with pytest.raises(RuntimeError):
        native.load_png_rgba8(str(path))


def test_upsample_preserves_identity_and_constant_alpha(native):
    arr = np.full((9, 13, 4), [50, 100, 200, 128], dtype=np.uint8)
    np.testing.assert_array_equal(native.upsample_rgba8(arr, 13, 9), arr)
    np.testing.assert_array_equal(native.upsample_rgba8(arr, 37, 25),
                                  np.full((25, 37, 4), [50, 100, 200, 128], dtype=np.uint8))


def test_upsample_transparent_color_cannot_bleed(native):
    arr = np.full((8, 8, 4), [255, 0, 0, 255], dtype=np.uint8)
    arr[:, 4:] = [0, 0, 255, 0]
    out = native.upsample_rgba8(arr, 32, 32)
    visible = out[..., 3] > 0
    assert np.all(out[..., 2][visible] == 0)
    assert np.all(out[..., 0][visible] == 255)


@pytest.mark.parametrize('size', [(7, 8), (8.5, 9), (20000, 9)])
def test_upsample_rejects_invalid_dimensions(native, size):
    with pytest.raises(ValueError):
        native.upsample_rgba8(np.zeros((8, 8, 4), np.uint8), *size)


@pytest.mark.parametrize("flags", [0,16,32,48])
@pytest.mark.parametrize("channels", [3,4])
def test_tga_into_known_shape(native,tmp_path,flags,channels):
    h,w=35,87
    x=np.random.default_rng(742).integers(0,256,(h,w,4),np.uint8)
    if channels==3:
        x[:,:,3]=255
    path=tmp_path/'out.tga'
    header=bytearray(18)
    header[0]=3
    header[2]=2
    header[12],header[14],header[16],header[17]=w,h,channels*8,flags
    src=x if flags & 32 else x[::-1]
    if flags & 16:
        src=src[:,::-1]
    path.write_bytes(header+b'abc'+src[:,:,[2,1,0,3][:channels]].tobytes())
    out=np.empty_like(x)
    native.load_tga_into(str(path),out)
    np.testing.assert_array_equal(x,out)
    np.testing.assert_array_equal(x,native.load_png_rgba8(str(path)))
    with pytest.raises(RuntimeError):
        native.load_tga_into(str(path),out[:-1])
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(RuntimeError):
        native.load_tga_into(str(path),out)


@pytest.mark.parametrize("h,w", [(1,1),(255,64),(1,16384),(257,255),(1080,1920)])
def test_raw_png_blocks(native,tmp_path,monkeypatch,h,w):
    monkeypatch.setenv('AR_CUDA_PNG_COMPRESSION','0')
    x=np.random.default_rng(5).integers(0,256,(h,w,4),np.uint8)
    p=tmp_path/'check.png'
    native.save_png_rgba8(str(p),x)
    with Image.open(p) as img:
        img.verify()
    np.testing.assert_array_equal(np.asarray(Image.open(p)),x)
