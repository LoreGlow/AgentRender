import os, subprocess, time, sys, json
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
D = Path(os.environ.get("AR_BENCH_OUT", ROOT / "benchmark_suite/results/blender_nvidia"))
ASSETS = Path(os.environ.get("AR_AAA_SCENES", ROOT / "benchmark_suite/aaa_scenes"))
from agentrender.platform_utils import resolve_blender_bin
from agentrender import AgentRenderClient


def check(r):
    if not r.get("ok"):
        raise RuntimeError(r)
    return r


def run(name, scene, target, delta):
    folder = D / name
    folder.mkdir(exist_ok=True, parents=True)
    pixelbuf = bytearray(1920 * 1080 * 4)
    port = 19871
    proc = subprocess.Popen(
        [
            resolve_blender_bin(),
            "-b",
            str(ASSETS / scene),
            "-t",
            "16",
            "-P",
            str(ROOT / "agentrender/backends/blender_daemon.py"),
            "--",
            "--port",
            str(port),
            "--out",
            str(folder),
        ],
        env=dict(
            os.environ,
            AR_NATIVE_BACKEND="nvidia",
            AR_CUDA_PNG_COMPRESSION="0",
            AR_NVIDIA_DENOISER="scene",
            AGENTRENDER_ACCEL="cuda",
        ),
        stdout=open(folder / "daemon.log", "w"),
        stderr=subprocess.STDOUT,
    )
    cli = AgentRenderClient(port=port, timeout=300)
    rows = []
    try:
        for i in range(600):
            try:
                if cli.ping().get("ok"):
                    break
            except (OSError, ValueError):
                pass
            if proc.poll() != None:
                raise RuntimeError("Blender exited")
            time.sleep(0.25)
        else:
            raise RuntimeError("timeout")

        def render(tag, mode="cycles_persist_baseline", q="near_lossless", fmt="png", spp=64, **kw):
            path = folder / (tag + ".png")
            if q == "strict_1px":
                kw.update(deterministic_1px=True, use_adaptive_sampling=False)
            start = time.perf_counter()
            r = check(
                cli.render_explicit(
                    mode,
                    w=1920,
                    h=1080,
                    quality_mode=q,
                    out=path.name,
                    samples=spp,
                    output_format=fmt,
                    **kw,
                )
            )
            if fmt == "shm":
                with (Path("/dev/shm") / r["shm_name"].lstrip("/")).open("rb", buffering=0) as f:
                    if f.readinto(pixelbuf) != len(pixelbuf):
                        raise RuntimeError("short SHM")
            ms = (time.perf_counter() - start) * 1000
            if fmt == "shm":
                Image.frombytes("RGBA", (1920, 1080), bytes(pixelbuf)).save(path, compress_level=0)
            assert (
                r["telemetry"]["compute_device_type"] == "OPTIX"
                and r["telemetry"]["image_backend"] == "nvidia_cuda"
            ), r
            print(
                name,
                tag,
                round(ms, 2),
                r.get("mode"),
                r.get("area_fraction"),
                r.get("tile_actions", r.get("promotion_reason")),
                flush=True,
            )
            return dict(file=str(path), wall_ms=ms, resp=r)

        def record(label, b, a, before=None):
            rows.append(dict(scene=name, label=label, b=b, a=a, before=before))
            (folder / "timing.json").write_text(json.dumps(rows, indent=1))

        def move(s):
            return check(cli.move(target, *[v * s for v in delta]))

        for i in range(2):
            render("warm" + str(i), q="strict_1px", spp=2)
        for i in range(6):
            results = {}
            order = ["ref", "png", "shm"] if i % 2 == 0 else ["shm", "png", "ref"]
            for f in order:
                tag = "strict_" + f + str(i)
                results[f] = (
                    render(tag, q="strict_1px")
                    if f == "ref"
                    else render(tag, "cycles_opt", "strict_1px", f, nvidia_tier="strict")
                )
            if i:
                for f in ("png", "shm"):
                    record("strict_" + f, results["ref"], results[f])
        render("adapt_warm", spp=2)
        # Consecutive independent GT sequence. Avoid resetting the candidate's crop settings between edits.
        refs = []
        for i in range(8):
            move(1 if i % 2 == 0 else -1)
            refs.append(render("gt" + str(i)))
        profiles = [
            ("balanced", "shm", 64, "visible"),
            ("balanced", "png", 64, "visible"),
            ("relaxed", "shm", 32, "visible"),
            ("relaxed", "shm", 28, "visible"),
            ("relaxed", "shm", 26, "visible"),
            ("relaxed", "png", 28, "visible"),
        ]
        if name == "BMW27":
            profiles += [("balanced", "shm", 64, "mixed"), ("relaxed", "shm", 24, "visible")]
        for tier, fmt, spp, policy in profiles:
            label = f"{tier}_{policy}_{spp}_{fmt}"
            render(label + "_seed", "cycles_opt")
            for i in range(8):
                move(1 if i % 2 == 0 else -1)
                a = render(
                    label + "_" + str(i),
                    "cycles_roi",
                    "near_lossless",
                    fmt,
                    nvidia_tier=tier,
                    nvidia_roi_policy=policy,
                    nvidia_patch_samples=spp,
                )
                if i >= 3:
                    record(label, refs[i], a, refs[i - 1]["file"])
        move(1)
        guard = render("guard", "cycles_roi", nvidia_tier="balanced")
        assert guard["resp"].get("promotion_reason") == "nvidia_profile_changed"
        move(-1)
        strict = render("strict_guard", "cycles_roi", nvidia_tier="strict")
        assert strict["resp"]["mode"] == "cycles_opt" and strict["resp"]["quality_mode"] == "strict_1px"
    finally:
        try:
            cli.shutdown()
            proc.wait(timeout=20)
        except Exception:
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    for case in [
        ("Classroom", "classroom/classroom.blend", "blackboardLamp", (0.1, 0.05, 0.02)),
        ("BMW27", "bmw27/bmw27/bmw27_gpu.blend", "plate", (0.05, 0.04, 0.02)),
    ]:
        if len(sys.argv) == 1 or case[0] in sys.argv:
            run(*case)
