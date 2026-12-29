"""Registry integration without requiring a GPU for dispatch/validation tests."""
import numpy as np
import pytest
from agentrender.accelerators.cuda_plugin import CUDAAcceleratorPlugin
from agentrender.accelerators.base import RawRGBA8Buffer
from agentrender.metrics import classify_quality_tier


def test_upstream_classifier_checks_alpha():
    assert classify_quality_tier(dict(psnr_db=99.99, ssim=1., mae=0.,
                                     max_abs_err=0., alpha_max_err=255.)) != 'Tier1_Strict1px'


def test_cuda_plugin_handles_shared_raw_buffer():
    buf = RawRGBA8Buffer((__import__('ctypes').c_uint8 * 24)(), 3, 2)
    view = CUDAAcceleratorPlugin()._array(buf)
    view[:] = 123
    assert buf.buf[0] == 123 and view.shape == (2, 3, 4)


def test_missing_numpy_does_not_break_registry_import():
    import subprocess,sys
    script = '''
import sys
sys.modules['numpy'] = None
import agentrender.accelerators
from agentrender.accelerators.cuda_plugin import CUDAAcceleratorPlugin
p = CUDAAcceleratorPlugin()
assert not p.available or p.native.raw_buffers
'''
    subprocess.run([sys.executable, '-c', script], check=True, capture_output=True)


def test_cuda_registered_lanczos_writes_output_buffer(tmp_path):
    plugin = CUDAAcceleratorPlugin()
    if not plugin.available:
        pytest.skip(plugin.unavailable_reason)
    arr = np.full((8, 8, 4), [10, 20, 30, 255], np.uint8)
    path = str(tmp_path/'in.png');plugin.save_png_rgba8(path, arr)
    dst = plugin.get_scratch_rgba8(16, 16)
    plugin.lanczos3_upsample_file(path, '', 16, 16, out_buf=dst)
    np.testing.assert_array_equal(plugin._array(dst), np.full((16,16,4), [10,20,30,255],np.uint8))


@pytest.mark.parametrize("w,h", [(1, 1), (511, 383), (513, 385), (1921, 1081)])
def test_png_sub_stripes_match_rgba(tmp_path, monkeypatch, w, h):
    from PIL import Image
    plugin = CUDAAcceleratorPlugin()
    if not plugin.available:
        pytest.skip(plugin.unavailable_reason)
    monkeypatch.setenv("AR_CUDA_PNG_COMPRESSION", "1")
    rgba = np.random.default_rng(823).integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    path = tmp_path/"striped.png"
    plugin.save_png_rgba8(str(path), rgba)
    with Image.open(path) as im:
        im.verify()
    with Image.open(path) as im:
        np.testing.assert_array_equal(np.asarray(im), rgba)
