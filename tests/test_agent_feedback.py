import os
import sys
from unittest.mock import Mock

import numpy as np
import pytest

from agentrender import AgentRenderClient, dispatch_tool_call
from agentrender.layout import validate_animation, validate_transforms
from agentrender.viewport import GameViewport, _HEADER, _MAGIC


@pytest.mark.parametrize("edits", [
    [], [{"obj":"a","dx":1}]*513, [None], [{"obj":"", "dy":1}], [{"obj":"x"}],
    [{"obj":"x","location":[0,1]}], [{"obj":"x","op":"shutdown"}],
    [{"obj":"x","scale":[1,1,float("nan")]}], [{"obj":"x","dx":True}],
    [{"obj":"x","location":[1,2,3],"dy":0}],
])
def test_invalid_layout(edits):
    with pytest.raises(ValueError):
        validate_transforms(edits)


def test_grouped_dispatch_and_cache():
    cli = AgentRenderClient()
    cli._call = Mock(return_value={"ok":True})
    cli.state.has_cached_frame = True
    edits = [{"obj":"a","dx":1}, {"obj":"a","rotation_deg":[0,0,25]}, {"obj":"b","scale":[1,2,3]}]
    dispatch_tool_call(cli,"transform_many",{"edits":edits})
    cli._call.assert_called_once_with(dict(op="transform_many", edits=edits))
    assert cli.state.dirty_objects == {"a","b"} and not cli.state.has_cached_frame


def test_no_replay_of_relative_batch_after_disconnect():
    cli = AgentRenderClient()
    sock = Mock()
    sock.recv.return_value = b""
    cli._ensure_sock = Mock(return_value=sock)
    with pytest.raises(ConnectionResetError):
        cli.transform_many([{"obj":"a","dx":1}])
    assert sock.sendall.call_count == 1


@pytest.mark.parametrize("key,value", [
    ("frame_start",-1), ("frames",0), ("frames",9), ("samples",0), ("w",2), ("tier","fast"),
])
def test_animation_validation(key,value):
    opts = dict(frame_start=1,frames=4,w=640,h=360,tier="strict",samples=16)
    opts[key] = value
    with pytest.raises(ValueError):
        validate_animation(opts)


def test_animation_limits_and_shape():
    cli = AgentRenderClient()
    cli._call = Mock(return_value={"ok":True})
    with pytest.raises(ValueError):
        cli.render_animation_batch(1,8,w=3840,h=2160)
    cli.state.has_cached_frame = True
    cli.render_animation_batch(12,1)
    assert not cli.state.has_cached_frame
    assert cli._shm_layout(dict(mode="animation_batch",shm_name="abc",frames=1,res="8x4"))[1] == (1,4,8,4)


@pytest.mark.skipif(sys.platform != "linux", reason="Linux viewport")
def test_viewport_coherent_reads_and_backpressure(tmp_path, monkeypatch):
    import fcntl
    path = tmp_path/"stream"
    path.touch(mode=0o600)
    def header(pid=55):
        return _HEADER.pack(_MAGIC,8,1,2,1,3,2,1,pid,5)
    original = os.open
    monkeypatch.setattr(os,"open",lambda name,flags: original(path,flags))
    with GameViewport(55) as vp, path.open("wb",buffering=0) as writer:
        assert vp.read() is None
        writer.write(header())
        with pytest.raises(RuntimeError,match="Short"):
            vp.read()
        writer.write(bytes(range(24)))
        fcntl.flock(writer,fcntl.LOCK_EX)
        assert vp.read() is None
        fcntl.flock(writer,fcntl.LOCK_UN)
        with monkeypatch.context() as check:
            check.setattr(fcntl, "flock", Mock(side_effect=AssertionError("redundant reader lock")))
            assert vp.read(after=8) is None
        assert vp.read(after_ns=2) is None and vp.read(after=7).sequence == 8
        assert vp.read(max_age_ms=1) is None
        pixels = np.empty((2,3,4),np.uint8)
        frame = vp.read(out=pixels)
        assert frame.pixels is pixels and pixels.tobytes()==bytes(range(24))
        assert (frame.sequence,frame.publication,frame.skipped,frame.order)==(8,5,1,"BGRA")
        with pytest.raises(ValueError):
            vp.read(out=pixels[:,::-1])
        writer.seek(0)
        writer.write(header(56))
        with pytest.raises(RuntimeError,match="header"):
            vp.read()
    with pytest.raises(ValueError,match="Closed"):
        vp.read()


@pytest.mark.parametrize("checks", [
    [], [{"obj": "unit"}] * 513, [None], [{"obj": ""}], [{"obj": "x", "support": 1}],
    [{"obj": "x", "op": "shutdown"}], [{"obj": "foo\0bar"}], [{"support": "wall"}],
])
def test_invalid_spatial_batch(checks):
    cli = AgentRenderClient()
    cli._call = Mock()
    with pytest.raises(ValueError):
        cli.verify_spatial_many(checks)
    cli._call.assert_not_called()


def test_spatial_many_dispatch_is_read_only():
    cli = AgentRenderClient()
    cli._call = Mock(return_value={"ok": True})
    cli.state.has_cached_frame = True
    queries = [{"obj": "stone", "support": "ground"}, {"obj": "stone"}]
    dispatch_tool_call(cli, "verify_spatial_many", {"checks": queries})
    cli._call.assert_called_once_with({"op": "verify_spatial_many", "checks": queries})
    assert cli.state.has_cached_frame


@pytest.mark.parametrize("values", [[], [1]*9, True, [float("nan")], [34], ["1"], [False]])
def test_invalid_exposure_batch(values):
    cli = AgentRenderClient()
    cli._call = Mock()
    with pytest.raises(ValueError):
        cli.render_exposures(values)
    cli._call.assert_not_called()


def test_exposure_batch_layout_and_limits():
    cli = AgentRenderClient()
    cli._call = Mock(return_value={"ok": True})
    cli.state.has_cached_frame = True
    dispatch_tool_call(cli, "render_exposures", {"exposures": [-2, 0, 2], "tier": "strict"})
    assert not cli.state.has_cached_frame
    assert cli._call.call_args.args[0]["tier"] == "strict"
    info = dict(mode="exposure_batch", frames=3, res="1280x720", shm_name="ar")
    assert cli._shm_layout(info) == ("ar", (3, 720, 1280, 4))
    with pytest.raises(ValueError):
        cli._shm_layout(dict(info, res="4096x4096"))
    with pytest.raises(ValueError):
        cli.render_exposures([0,1,2], w=4096, h=4096)


def test_pipeline_audit_separates_legacy_age_and_completed_fps():
    from benchmark_suite.probe_viewport import analyze
    lines = ["Command Line: -ARViewportAudit -ARViewportPipelined -game"]
    for seq in range(1, 426):
        lines.append(f"ARProbe {seq} {seq*10000000} 1000 {seq} 0")
        if seq % 60 == 0:
            lines.append(f"ARBoundary {seq} {seq*10000000}")
    frames = [dict(sequence=seq, age_ms=age, copy_ms=1, ready_ms=age-1, std=31, sample_sum=123)
              for seq,age in ((130, 24), (250, 12), (370, 10))]
    data = analyze("\n".join(lines), frames)
    assert data["async"]["published"] == data["pipelined"]["published"] == 50
    assert data["client"]["age_ms"]["p50"] == 24
    assert data["pipeline_client"]["age_ms"]["p50"] == 12
    assert data["pipelined"]["completed_fps"] == pytest.approx(100)
    legacy = analyze("\n".join(lines[1:]), frames)
    assert legacy["async"]["published"] == 100 and "pipelined" not in legacy


@pytest.mark.skipif(sys.platform != "linux", reason="Linux viewport")
@pytest.mark.parametrize("mapped", [True, False])
def test_viewport_owned_regions_resize_and_truncation(tmp_path, monkeypatch, mapped):
    path = tmp_path/"stream"
    path.touch(mode=0o600)
    original = os.open
    monkeypatch.setattr(os, "open", lambda name, flags: original(path, flags))
    if not mapped:
        monkeypatch.setattr("agentrender.viewport.mmap.mmap", Mock(side_effect=OSError()))
    with GameViewport(55) as vp, path.open("wb", buffering=0) as writer:
        def publish(seq, height, width):
            image = np.arange(height*width*4, dtype=np.uint8).reshape(height, width, 4) + seq
            writer.seek(0)
            writer.write(_HEADER.pack(_MAGIC, seq, 1, 2, 0, width, height, 2, 55, seq))
            writer.write(image.tobytes())
            return image

        first = publish(1, 5, 7)
        frame = vp.read(region=(1, 1, 5, 3), step=2)
        assert frame.order == "RGBA"
        assert vp.read(after=1, step=2) is None
        for seq, size in enumerate(((11, 13), (2, 3), (4, 7)), start=2):
            image = publish(seq, *size)
            out = np.empty_like(image[::3, ::3])
            assert vp.read(step=3, out=out).pixels is out
            np.testing.assert_array_equal(out, image[::3, ::3])
            np.testing.assert_array_equal(vp.read().pixels, image)
        np.testing.assert_array_equal(frame.pixels, first[1:4:2, 1:6:2])
        for region in ((-1, 0, 1, 1), (1, 1, 7, 1), (0, 0, 0, 1), (1, 2), (True, 1, 1, 1)):
            with pytest.raises(ValueError):
                vp.read(region=region)
        for step in (False, 0, -1, 1.5, 4097):
            with pytest.raises(ValueError):
                vp.read(step=step)
        with pytest.raises(ValueError):
            vp.read(step=2, out=image)
        writer.truncate(_HEADER.size + 4)
        with pytest.raises(RuntimeError, match="Short"):
            vp.read(region=(0, 0, 1, 1))


@pytest.mark.skipif(sys.platform != "linux", reason="Linux viewport")
def test_parallel_viewport_exact_copy_and_cleanup(tmp_path, monkeypatch):
    path = tmp_path/"stream"
    path.touch(mode=0o600)
    source = np.random.default_rng(5).integers(256, size=(731, 1237, 4), dtype=np.uint8)
    path.write_bytes(_HEADER.pack(_MAGIC, 7, 1, 2, 1, 1237, 731, 1, 77, 5) + source.tobytes())
    original = os.open
    monkeypatch.setattr(os, "open", lambda name, flags: original(path, flags))
    for n in (1, 3, 6):
        with GameViewport(77, copy_threads=n) as vp:
            frame = vp.read()
            assert (vp._pool is None) == (n == 1)
            np.testing.assert_array_equal(frame.pixels, source)
            np.testing.assert_array_equal(vp.read(region=(4, 2, 1231, 715)).pixels, source[2:717, 4:1235])
        assert vp._pool is None and vp._mapping is None
    for invalid in (0, True, 1.5, 17):
        with pytest.raises(ValueError):
            GameViewport(77, copy_threads=invalid)
