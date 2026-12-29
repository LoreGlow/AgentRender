"""Compare fully independent Blender PNG renders on identical cameras and quality settings."""
import argparse
import json
import os
import sys
import subprocess
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageStat

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from agentrender.metrics import compute_image_metrics, evaluate_quality


def grade(group):
    rows = []
    for path in group:
        traces = [json.loads(s) for s in (path/'trace.jsonl').read_text().splitlines()]
        if [v['idx'] for v in traces] != list(range(5)):
            raise ValueError('Missing views')
        rows.append(traces)
    for idx in range(5):
        native = rows[0][idx]
        for path, series in zip(group, rows):
            row = series[idx]
            p = path/f'{idx}.png'
            with Image.open(p) as im:
                if im.size != tuple(native['settings'][8:10]) or max(ImageStat.Stat(im.convert('RGB')).stddev) < 1:
                    raise ValueError(f'Blank or wrong-size image {p}')
            if row['settings'] != native['settings'] or row['devices'] != native['devices']:
                raise ValueError(f'Unmatched {p}: {row} vs {native}')
            row['scene'], row['round'] = path.parents[2].name, int(path.parent.name)
            if row['arm'] != 'native':
                m = compute_image_metrics(p, group[0]/p.name)
                row.update(metrics=m, passed=evaluate_quality(m, row['tier'])['pass'] is True)
    return [item for series in rows for item in series]


def main():
    ap = argparse.ArgumentParser()
    for arg in ('blender','baseline','out'):
        ap.add_argument('--'+arg, type=Path, required=True)
    ap.add_argument('--candidate', type=Path, default=HERE.parent)
    ap.add_argument('--scenes', nargs='+', required=True, type=Path)
    ap.add_argument('--tiers', nargs='+', choices=['strict','balanced','relaxed'],
                    default=['strict','balanced','relaxed'])
    ap.add_argument('--rounds', type=int, default=2)
    ap.add_argument('--score-only', action='store_true')
    ap.add_argument('--worker', type=Path)
    ap.add_argument('--candidate-cuda', type=Path)
    ap.add_argument('--baseline-cuda', type=Path)
    ap.add_argument('--parallel-control', action='store_true',
                    help="Only compare 16-thread native, persistent and worker strict frames")
    args = ap.parse_args()
    if args.parallel_control:
        if not args.worker:
            ap.error("--parallel-control needs a worker")
        args.tiers = ["strict"]
    if len(set(p.stem for p in args.scenes)) != len(args.scenes) or args.rounds < 1:
        raise ValueError('Require distinct scenes and positive rounds')
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=args.score_only)
    groups = []
    for rep in range(1, args.rounds+1):
        for j, scene in enumerate(args.scenes):
            for tier in args.tiers:
                strict = tier == 'strict'
                arms = ['native','persistent','baseline','candidate']
                if strict and args.worker:
                    arms.append('worker')
                if args.parallel_control:
                    arms = ["native", "persistent", "worker"]
                root = out/scene.stem/tier/str(rep)
                groups.append([root/a for a in arms])
                if args.score_only:
                    continue
                for arm in (arms if (j+rep)%2 else reversed(arms)):
                    path = root/arm
                    path.mkdir(parents=True)
                    env = dict(os.environ, AR_NATIVE_BACKEND='nvidia', AGENTRENDER_ACCEL='cuda',
                               AR_NVIDIA_DENOISER='scene', AR_CUDA_PNG_COMPRESSION='1')
                    for name in ('AR_BENCH_PACKAGE','AR_OPTIX_STABLE_BVH','AR_CYCLES_STRICT_SYNC','AR_KEEP_PASSES'):
                        env.pop(name, None)
                    if arm in ('baseline','candidate','worker'):
                        lib = args.baseline_cuda if arm == 'baseline' else args.candidate_cuda
                        if lib:
                            env['AR_CUDA_LIB'] = str(lib.resolve(strict=True))
                        env['AR_BENCH_PACKAGE'] = str((args.baseline if arm == 'baseline' else args.candidate).resolve())
                    if arm == 'worker':
                        env['AR_CYCLES_STRICT_SYNC'] = '1'
                    cmd = [args.worker if arm == 'worker' else args.blender, '-b', '--factory-startup',
                           '--disable-autoexec', '-t', '1' if strict and arm != 'worker' and not args.parallel_control else '16',
                           scene.resolve(strict=True), '--python-exit-code','3','-P',HERE/'probe_optix_png.py',
                           '--','--out',path,arm,tier,'1280','720','8']
                    print(path.relative_to(out),flush=True)
                    with (path/'render.log').open('w') as stream:
                        subprocess.run(cmd,env=env,cwd=path,stdout=stream,stderr=subprocess.STDOUT,
                                       check=True,timeout=1800)
    with ProcessPoolExecutor(max_workers=5) as pool:
        result = [r for group in pool.map(grade, groups) for r in group]
    (out/'result.json').write_text(json.dumps(result,indent=1))


if __name__ == '__main__':
    main()
