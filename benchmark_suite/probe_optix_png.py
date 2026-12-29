"""Blender child for original OptiX and installed SDK comparisons, one process for each arm."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import bpy


def render_series(out, arm, tier, width, height, samples):
    scene = bpy.context.scene
    r, c = scene.render, scene.cycles
    if not scene.camera:
        raise RuntimeError("Active camera required")
    strict = tier == 'strict'
    lens = scene.camera.data.lens
    if arm in ('native', 'persistent'):
        prefs = bpy.context.preferences.addons['cycles'].preferences
        prefs.compute_device_type = 'OPTIX'
        prefs.refresh_devices()
        for dev in prefs.devices:
            dev.use = dev.type == 'OPTIX'
        devices = [dev.name for dev in prefs.devices if dev.use]
        if not devices or 'agentrender' in sys.modules:
            raise RuntimeError("Native OptiX isolation failed")
        r.engine = 'CYCLES'
        c.device = 'GPU'
        c.samples = samples
        c.use_animated_seed = False
        c.seed = 0
        c.use_adaptive_sampling = not strict
        c.denoising_use_gpu = True
        c.use_auto_tile = c.use_camera_cull = False
        if strict:
            c.debug_bvh_type = 'STATIC_BVH'
        else:
            r.compositor_device = 'GPU'
        r.resolution_x, r.resolution_y, r.resolution_percentage = width, height, 100
        r.dither_intensity = 0
        r.use_border = r.use_crop_to_border = r.use_motion_blur = False
        r.image_settings.file_format = 'PNG'
        r.image_settings.color_depth = '8'
        r.image_settings.compression = 15
        r.use_persistent_data = arm == 'persistent'
        sdk = None
    else:
        root = Path(os.environ['AR_BENCH_PACKAGE']).resolve(strict=True)
        sys.path.insert(0, str(root))
        from agentrender.backends import blender_daemon as sdk
        adapter = sdk.ensure_gpu_initialized()
        if (root not in Path(sdk.__file__).resolve().parents
                or adapter['compute_device_type'] != 'OPTIX' or not sdk.NVIDIA_ACC):
            raise RuntimeError("Wrong SDK or CUDA backend")
        devices = adapter['active_devices']
    library = os.environ.get('AR_CUDA_LIB') if sdk else None
    loaded = {Path(line.split(None, 5)[5].strip()).resolve()
              for line in Path('/proc/self/maps').read_text().splitlines()
              if 'libagentrender_cuda.so' in line}
    if (library and loaded != {Path(library).resolve(strict=True)}) or (not sdk and loaded):
        raise RuntimeError("Wrong CUDA library")
    binary = hashlib.sha256(Path(library).read_bytes()).hexdigest() if library else None
    for idx, factor in enumerate((1., .96, 1.04, 1.08, .92)):
        scene.camera.data.lens = lens * factor
        bpy.context.view_layer.update()
        path = out / f'{idx}.png'
        start = time.perf_counter()
        if sdk is None:
            r.filepath = str(path)
            if 'FINISHED' not in bpy.ops.render.render(write_still=True):
                raise RuntimeError('Native render failed')
            phases = {}
        else:
            result = sdk.handle_request(dict(op='render', mode='cycles_opt', out=path.name,
                output_format='png', nvidia_tier=tier, quality_mode='strict_1px' if strict else 'near_lossless',
                w=width, h=height, samples=samples))
            if not result.get('ok'):
                raise RuntimeError(result)
            phases = result.get('phase_ms', {})
        elapsed = 1000*(time.perf_counter()-start)
        if not path.is_file() or path.stat().st_size <= 100:
            raise RuntimeError(f'Missing PNG {path}')
        data = dict(cpu_threads=r.threads, cuda_sha256=binary, arm=arm, tier=tier, idx=idx, devices=devices, ms=elapsed, phases=phases,
                    bytes=path.stat().st_size, persistent=r.use_persistent_data,
                    settings=[c.device, c.samples, c.use_adaptive_sampling, c.denoiser,
                              c.use_denoising, c.seed, c.debug_bvh_type, r.compositor_device,
                              r.resolution_x, r.resolution_y, c.max_bounces, r.dither_intensity])
        with (out/'trace.jsonl').open('a') as stream:
            print(json.dumps(data), file=stream)


if __name__ == '__main__':
    flag, folder, arm, tier, *sizes = sys.argv[sys.argv.index('--')+1:]
    if flag != '--out':
        raise ValueError('Expected --out')
    render_series(Path(folder), arm, tier, *map(int, sizes))
