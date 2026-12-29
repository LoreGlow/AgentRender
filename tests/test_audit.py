"""The release criteria must reject plausible-looking, incomplete or unpaired data."""
import copy

import pytest

from benchmark_suite.release_gate import optix_summary, summarize, validate_inputs
from benchmark_suite.run_game_bench import summarize as game_summary
from benchmark_suite.ue_audit import (
    LIBRARIES, checked_path, independent_result, interval, latency, validate_manifest,
)


def sample():
    return dict(rgba_max_abs_err=0, ssim=1., psnr_db=90., alpha_max_err=0, pct_err_gt_20=0., mae=0.)


def manifest():
    ping = dict(world="A", accelerator="cuda", cpp_zerocopy=True, version="test")
    meta = {"protocol": dict(maps=["A"], repeats=6, compression="1", pin_static=False, audit=True),
            "modules": {key: "f"*64 for key in LIBRARIES}, "ping": ping, "A": {"ping": ping}}
    rows = []
    for profile in ("strict", "native"):
        strict = profile == "strict"
        for i in range(2, 8):
            order = ["opt", "base", "repeat"] if i % 2 else ["repeat", "base", "opt"]
            row = dict(i=i, scene="A", profile=profile, order=order, pin_static=False)
            for j, key in enumerate(order):
                resp = dict(ok=True, res="1920x1080", mode="ue_baseline")
                if key == "opt":
                    resp.update(mode="cycles_opt", internal_res=resp["res"], output_format="png",
                                quality_mode="strict_1px" if strict else "near_lossless",
                                show_flags_tier=3 if strict else 0)
                row[key] = dict(started_ns=j+1, ms=2 if key == "opt" else 4, resp=resp)
            rows.append(row)
    return meta, rows


def test_counterbalanced_protocol_and_failure_modes():
    meta, rows = manifest()
    assert validate_manifest(meta, rows) == ["A"]
    for bad in [rows[:-1], rows[:-1]+[rows[0]], rows+rows]:
        with pytest.raises(ValueError):
            validate_manifest(meta, bad)
    for change in [
        lambda r: r.update(order=["base", "opt", "repeat"]),
        lambda r: r["opt"]["resp"].update(internal_res="1280x720"),
        lambda r: r["opt"]["resp"].update(show_flags_tier=0),
        lambda r: r["base"]["resp"].update(ok=False),
        lambda r: r.update(pin_static=True),
        lambda r: r["repeat"].update(started_ns=9),
    ]:
        altered = copy.deepcopy(rows)
        change(altered[0])
        with pytest.raises(ValueError):
            validate_manifest(meta, altered)
    meta["modules"].clear()
    with pytest.raises(ValueError, match="identities"):
        validate_manifest(meta, rows)


def test_duplicate_or_blank_output_is_not_a_new_render(tmp_path):
    from PIL import Image
    import os
    target = tmp_path/"first.png"
    im = Image.new("RGB", (1920, 1080))
    im.save(target)
    with pytest.raises(ValueError, match="blank"):
        checked_path(tmp_path, target, set())
    im.putpixel((0, 0), (9, 8, 7))
    im.save(target)
    used = set()
    checked_path(tmp_path, target, used)
    other = tmp_path/"copy.png"
    os.link(target, other)
    with pytest.raises(ValueError, match="Reused"):
        checked_path(tmp_path, other, used)


def test_ue_noise_is_diagnostic_only():
    _, rows = manifest()
    for row in rows:
        row.update(metrics=sample(), control=sample())
    result = independent_result(rows, "strict", False)
    assert result["speedup"] == 2
    assert result["excess_mae"]["ci95"] == [0., 0.]
    assert independent_result(rows, "strict", True)["speedup"] is None
    rows[0]["control"]["rgba_max_abs_err"] = 100
    assert independent_result(rows, "strict", False)["speedup"] is None
    rows[0]["control"] = sample()
    rows[1]["metrics"]["rgba_max_abs_err"] = 2
    assert independent_result(rows, "strict", False)["speedup"] is None
    with pytest.raises(ValueError, match="Fixed-time"):
        summarize([{"pin_static": True}])


def test_bootstrap_reproducible_and_small_runs_have_no_interval():
    values = [1., 0., 3., 2., 5., 4.] * 2
    assert interval(values) == interval(values)
    assert interval(values)["mean"] == 2.5
    assert interval(values[:6])["ci95"] is None
    with pytest.raises(ValueError):
        interval(values[:-1])
    for invalid in (float("inf"), float("nan"), -1., 0., True):
        with pytest.raises(ValueError):
            latency([invalid])


def test_scene_names_alone_are_not_holdout_evidence(tmp_path):
    paths = [tmp_path/"one.blend", tmp_path/"two.blend"]
    for path in paths:
        path.write_bytes(b"same")
    with pytest.raises(ValueError, match="Identical"):
        validate_inputs(paths, ["MapA", "MapB"])
    paths[1].write_bytes(b"different")
    assert len(validate_inputs(paths, ["MapA", "MapB"])) == 2


def test_optix_arm_provenance_and_native_ratios():
    hashes = {"base": "a"*64, "opt": "b"*64}
    rows = [dict(arm=arm, scene="one", tier=tier, round=rep, idx=idx,
                 cpu_threads=1 if tier == "strict" else 16,
                 persistent=arm == "persistent", metrics=sample(), ms=4 if arm == "native" else 2,
                 cuda_sha256=hashes.get({"candidate": "opt", "baseline": "base"}.get(arm)))
            for tier in ("strict", "balanced", "relaxed") for rep in (1, 2) for idx in range(5)
            for arm in ("native", "persistent", "baseline", "candidate")]
    assert optix_summary(rows, ["one"], hashes)["strict/candidate"]["speedup"] == 2
    with pytest.raises(ValueError):
        optix_summary(rows[:-1], ["one"], hashes)
    for change in (dict(cpu_threads=16), dict(cuda_sha256=hashes["opt"]), dict(persistent=True)):
        with pytest.raises(ValueError):
            optix_summary([dict(rows[0], **change)] + rows[1:], ["one"], hashes)
    rows[3]["metrics"]["rgba_max_abs_err"] = 2
    assert optix_summary(rows, ["one"], hashes)["strict/candidate"]["speedup"] is None


def test_viewport_counts_are_not_client_observations():
    summary = {"verify_max_rgba": [0, 0, 0]}
    for phase in ("off", "sync", "async", "immediate", "pipelined"):
        summary[phase] = dict(completed_fps=60, published=50, skipped=0, interval_ms={})
    for name in ("client", "pipeline_client", "fresh_client"):
        summary[name] = {k: dict(n=32, p50=2, p95=4) for k in ("std", "age_ms", "copy_ms", "ready_ms")}
    result = game_summary({"summary": summary})
    assert result["verified"]
    assert result["pipelined"]["observed"] == 32
    summary["pipelined"]["published"] = 49
    assert not game_summary({"summary": summary})["verified"]


def test_camera_replay_checks_render_inputs_but_allows_order_changes():
    from benchmark_suite.ue_protocol import compare_setups, reference_cameras

    ref, _ = manifest()
    ref["ping"].update(backend="ue", device_name="gpu")
    ref["protocol"]["maps"] = ["/Game/A", "/Game/B"]
    ref["A"]["camera"] = dict(loc=[1, 2, 3], rot=[0, 0, 0], fov=75, exposure_ev100=1,
                              exposure_shutter=6.72, exposure_bias=0, exposure_fstop=4)
    ref["B"] = copy.deepcopy(ref["A"])
    trial = copy.deepcopy(ref)
    trial["protocol"]["maps"].reverse()
    trial["ping"]["version"] = "new"
    compare_setups(ref, trial)
    for key, val in (("loc", [1, 2]), ("rot", [1, 2, 3]), ("fov", True),
                     ("exposure_shutter", 0.064), ("exposure_bias", float("nan")),
                     ("exposure_fstop", 0)):
        altered = copy.deepcopy(trial)
        altered["A"]["camera"][key] = val
        with pytest.raises(ValueError):
            compare_setups(ref, altered)
    for change in (dict(maps=["/Game/A", "/Engine/B"]), dict(compression="0"),
                   dict(pin_static=True), dict(repeats=8), dict(audit=False)):
        with pytest.raises(ValueError):
            reference_cameras(ref, dict(trial["protocol"], **change))


def test_workload_rejects_unpaired_edits_and_reused_frames(tmp_path):
    import numpy as np
    from benchmark_suite.score_cycles_work import pairs, score
    import json

    a, b = tmp_path/"one_base", tmp_path/"one_opt"
    a.mkdir()
    b.mkdir()
    trace = dict(tag="view0", tier="strict", edits=0, workload=dict(width=2, height=2, edits_sha256="one"))
    for path in (a, b):
        (path/"trace.jsonl").write_text(json.dumps(trace))
    pair = next(pairs(tmp_path))
    name = "strict_view0.npy"
    np.save(a/name, np.ones((1, 2, 2, 4), dtype=np.uint8))
    (b/name).symlink_to(a/name)
    with pytest.raises(ValueError, match="Shared"):
        score(pair)
    trace["workload"]["edits_sha256"] = "other"
    (b/"trace.jsonl").write_text(json.dumps(trace))
    with pytest.raises(RuntimeError, match="Mismatched"):
        list(pairs(tmp_path))


def test_manifest_rejects_wrong_output_identity(tmp_path):
    from PIL import Image

    file = tmp_path/"one.png"
    image = Image.new("RGB", (1920, 1080))
    image.putpixel((1, 2), (1, 2, 3))
    image.save(file)
    with pytest.raises(ValueError, match="Wrong trial"):
        checked_path(tmp_path, file, set(), expected_name="two.png")
    with pytest.raises(ValueError, match="size differs"):
        checked_path(tmp_path, file, set(), size=1)


def test_exported_timings_keep_failures_without_claiming_speedups():
    from benchmark_suite.validation_csv import write_table
    import csv
    import io

    stream = io.StringIO()
    trial = ("ue", "rerender", "A", "strict", "native", "candidate", latency([12.]))
    opt = dict(latency([4.]), n=6, passed=6)
    write_table([trial + (opt, 6), trial + (opt, 5), trial + (dict(opt, passed=4), 6)], stream)
    rows = list(csv.DictReader(io.StringIO(stream.getvalue())))
    assert [r["speedup"] for r in rows] == ["3.00000", "", ""]
    assert all(float(r["arm_ms"]) == 4 for r in rows)


def test_scored_workload_requires_complete_edit_tasks(tmp_path):
    from benchmark_suite.release_gate import validate_workload

    hashes = {"base": "a"*64, "opt": "b"*64}
    scenes = [tmp_path/"demo.blend"]
    rows = [dict(scene=f"demo_{rep}", tag=tag, tier="strict", cuda_sha256=hashes,
                 workload=dict(devices=["GPU"], width=1280, height=720, samples=8),
                 edits=int(tag == "edit"), frames=[{}])
            for rep in (1, 2) for tag in ("view0", "view1", "view2", "view3", "edit")]
    validate_workload(rows, scenes, "strict", hashes)
    for bad in (rows[1:], rows + rows, rows[:-1] + [dict(rows[-1], edits=0)],
                rows[:-1] + [dict(rows[-1], cuda_sha256={})]):
        with pytest.raises(ValueError):
            validate_workload(bad, scenes, "strict", hashes)
