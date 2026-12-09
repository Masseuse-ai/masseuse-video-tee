"""The producer core: the online row assembler and the pose worker.

The assembler turns pose-cadence rows (6 fps here, 9 in production: the
slots `cadence.CadencePicker` picks) into one row per 30 fps frame, decided
as late as it must be (snap, bridge, or poseless) and never later; the
worker keeps the pose off the decode thread, drops when its queue is full,
and hands every slot to the assembler - and every real pose row to
`on_pose` - in slot order whatever order inference finishes in.
"""

from __future__ import annotations

import sys
import threading
from pathlib import Path

import numpy as np
import pytest

WORKLOAD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKLOAD / "producer"))
sys.path.insert(0, str(WORKLOAD / "pixel"))

from cadence import CadencePicker  # noqa: E402
from motion import POSE_SNAP_S, RowAssembler  # noqa: E402
from producer import MOUNT_ROOT, PoseWorker, Session, mounted_path  # noqa: E402
from telemetry import Telemetry  # noqa: E402


def pose_rows(count: int, pose_fps: float = 6.0) -> list[dict]:
    """`count` posed rows at the pose cadence - on the grid slots the
    producer's picker sends to the model, at those slots' times - the hips
    drifting a pixel a row so an interpolated row is told apart from a
    snapped one."""
    slots = CadencePicker(30.0, pose_fps).slots(count)
    return [
        {"frame": slot, "atS": round(slot / 30.0, 4),
         "box": [0.0, 0.0, 8.0, 8.0], "boxScore": 0.9, "people": 1,
         "keypoints": {"left_hip": [1.0 + i, 2.0, 0.9],
                       "right_hip": [3.0 + i, 2.0, 0.9]}}
        for i, slot in enumerate(slots)
    ]


def test_the_assembler_snaps_and_bridges_a_nine_fps_track():
    """At 9 fps the pose rows sit on slots 0, 3, 7, 10, ... (3-4-3): every
    picked slot's frame snaps to its own pose bit for bit, every frame
    between two poses is interpolated over a gap of 3 or 4 frames, and
    nothing is left poseless while the track is whole."""
    track = pose_rows(10, pose_fps=9.0)
    assert [row["frame"] for row in track] == [0, 3, 7, 10, 13, 17, 20, 23, 27, 30]
    assembler = RowAssembler(30.0)
    rows = []
    for row in track:  # as the decode loop does: a pose row, then a flush
        assembler.push_pose(row)
        rows.extend(assembler.flush())
    by_frame = {row["frame"]: row for row in rows}
    assert min(by_frame) == 0 and max(by_frame) >= 27
    for pose in track[:-1]:
        assert by_frame[pose["frame"]]["keypoints"] == pose["keypoints"]
    for frame, row in by_frame.items():
        assert row["keypoints"] is not None, f"frame {frame} was left poseless"
    # Frame 5 lies between the poses at 3 and 7: interpolated halfway
    # (the rows' atS are rounded to 4 decimals, as the wire's are).
    assert by_frame[5]["keypoints"]["left_hip"][0] == pytest.approx(2.0 + 0.5, abs=1e-3)
    # Frame 8 lies between 7 and 10: a third of the way.
    assert by_frame[8]["keypoints"]["left_hip"][0] == pytest.approx(3.0 + 1 / 3, abs=1e-3)


def test_the_assembler_waits_for_the_far_endpoint_of_a_bridge():
    """A dropped pose row advances the clock; the frames between the last
    tracked row and the drop must not be decided until the row after the
    drop arrives (bridged) or the bridge horizon passes (poseless)."""
    track = pose_rows(12)
    drop = 6
    track[drop]["keypoints"] = None
    assembler = RowAssembler(30.0)
    for row in track[:drop + 1]:
        assembler.push_pose(row)
    early = assembler.flush()
    last_tracked = float(track[drop - 1]["atS"])
    assert early, "frames up to the last tracked row are final"
    assert all(row["atS"] <= last_tracked + POSE_SNAP_S for row in early), (
        "frames past the last tracked row were decided before their bridge's "
        "far endpoint could arrive")
    assembler.push_pose(track[drop + 1])
    late = assembler.flush()
    between = [row for row in late
               if last_tracked < row["atS"] < float(track[drop + 1]["atS"])]
    assert between and all(row["keypoints"] is not None for row in between)


def test_the_assembler_never_deadlocks_on_a_lost_tracker():
    """Keypoint-less pose rows advance the clock; the affected frames emit
    with no pose instead of waiting for one."""
    assembler = RowAssembler(30.0)
    for index in range(6):
        assembler.push_pose({"frame": index, "atS": round(index / 6.0, 4),
                             "keypoints": None})
    rows = assembler.flush()
    assert len(rows) >= 24
    assert all(row["keypoints"] is None for row in rows)


def test_a_full_pose_queue_drops_and_advances_the_clock_in_slot_order():
    """Drops are counted at once but reach the assembler behind the slots
    queued ahead of them, so the clock never runs past a pose still being
    inferred."""
    class LatePose:
        def step(self, rgb, index, at_s):
            return {"frame": index, "atS": round(at_s, 4),
                    "box": [0.0, 0.0, 8.0, 8.0], "boxScore": 0.9,
                    "people": 1,
                    "keypoints": {"left_hip": [1.0, 2.0, 0.9],
                                  "right_hip": [3.0, 2.0, 0.9]}}

    telemetry = Telemetry()
    assembler = RowAssembler(30.0)
    recorded: list[dict] = []
    worker = PoseWorker(LatePose(), assembler, threading.Lock(), telemetry,
                        on_row=recorded.append)
    frame = np.zeros((8, 8, 3), np.uint8)
    for index in range(0, 40, 5):
        worker.submit(frame, index, index / 30.0)
    dropped = telemetry.snapshot()["counters"].get("poseDropped", 0)
    assert dropped >= 6, "queue depth is 2; the rest must drop, counted"
    assert assembler.clock_s is None, (
        "the dropped rows wait behind the two slots still in the queue")
    assert recorded == []

    worker.start()
    import time
    deadline = time.monotonic() + 2.0
    while len(recorded) < 8 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stopping.set()
    worker.join(timeout=1.0)

    assert [row["frame"] for row in recorded] == list(range(0, 40, 5)), (
        "every slot is a captured row, in slot order")
    assert assembler.clock_s == pytest.approx(35 / 30.0, abs=1e-4)
    assert len(assembler.flush()) > 0
    assert sum(1 for row in recorded if row.get("dropped")) == dropped
    assert all(row["keypoints"] is None for row in recorded
               if row.get("dropped"))
    assert all(row["wallS"] > 0 for row in recorded)


def test_a_drop_behind_a_slow_pose_does_not_move_the_clock_first():
    """The order the assembler sees: a slow slot 0, a drop at slot 5 (known
    first), a posed slot 10 - delivered 0, 5, 10, with the drop held until
    the slow inference reports."""
    import time

    class SlowFirst:
        def step(self, rgb, index, at_s):
            if index == 0:
                time.sleep(0.3)
            return {"frame": index, "atS": round(at_s, 4),
                    "box": [0.0, 0.0, 8.0, 8.0], "boxScore": 0.9,
                    "people": 1,
                    "keypoints": {"left_hip": [1.0, 2.0, 0.9],
                                  "right_hip": [3.0, 2.0, 0.9]}}

    telemetry = Telemetry()
    assembler = RowAssembler(30.0)
    seen: list[float] = []
    original = assembler.push_pose

    def spy(row):
        seen.append(row["atS"])
        original(row)

    assembler.push_pose = spy
    worker = PoseWorker(SlowFirst(), assembler, threading.Lock(), telemetry,
                        queue_depth=1)
    worker.start()
    frame = np.zeros((8, 8, 3), np.uint8)
    worker.submit(frame, 0, 0.0)
    time.sleep(0.05)  # slot 0 is now inside the slow step
    worker.submit(frame, 5, 5 / 30.0)  # fills the depth-1 queue
    worker.submit(frame, 10, 10 / 30.0)  # refused: the drop
    time.sleep(0.05)
    assert seen == [], "the drop must not reach the assembler ahead of slot 0"
    deadline = time.monotonic() + 2.0
    while len(seen) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stopping.set()
    worker.join(timeout=1.0)
    assert seen == [0.0, round(5 / 30.0, 4), round(10 / 30.0, 4)]
    assert telemetry.snapshot()["counters"]["poseDropped"] == 1


def test_the_worker_records_posed_and_errored_rows_with_the_wall_clock():
    class FlakyPose:
        def step(self, rgb, index, at_s):
            if index == 5:
                raise RuntimeError("cuda hiccup")
            return {"frame": index, "atS": round(at_s, 4),
                    "box": [0.0, 0.0, 8.0, 8.0], "boxScore": 0.9,
                    "people": 1,
                    "keypoints": {"left_hip": [1.0, 2.0, 0.9],
                                  "right_hip": [3.0, 2.0, 0.9]}}

    telemetry = Telemetry()
    assembler = RowAssembler(30.0)
    recorded: list[dict] = []
    worker = PoseWorker(FlakyPose(), assembler, threading.Lock(), telemetry,
                        on_row=recorded.append)
    worker.start()
    frame = np.zeros((8, 8, 3), np.uint8)
    import time
    for index in (0, 5, 10):
        worker.submit(frame, index, index / 30.0)
        time.sleep(0.05)
    deadline = time.monotonic() + 2.0
    while len(recorded) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stopping.set()
    worker.join(timeout=1.0)

    assert [row["frame"] for row in recorded] == [0, 5, 10]
    assert recorded[0]["keypoints"]["left_hip"] == [1.0, 2.0, 0.9]
    assert "dropped" not in recorded[0] and "error" not in recorded[0]
    assert recorded[1]["keypoints"] is None
    assert "cuda hiccup" in recorded[1]["error"]
    assert all(row["wallS"] > 1.6e9 for row in recorded)
    assert telemetry.snapshot()["counters"]["poseErrors"] == 1


def test_the_worker_hands_every_real_pose_row_to_on_pose_with_the_frame_size():
    """`on_pose(row, flags, frame_size)` sees the worker's own rows - posed,
    dropped or errored, never the assembler's interpolated ones - in slot
    order, with the size of the frames it was fed."""
    class OnePose:
        def step(self, rgb, index, at_s):
            if index == 5:
                raise RuntimeError("cuda hiccup")
            keypoints = None if index == 10 else {
                "left_hip": [40.0, 30.0, 0.9], "right_hip": [40.0, 50.0, 0.9],
            }
            return {"frame": index, "atS": round(at_s, 4), "keypoints": keypoints}

    telemetry = Telemetry()
    seen: list[tuple[dict, dict, tuple[int, int] | None]] = []
    recorded: list[dict] = []
    worker = PoseWorker(OnePose(), RowAssembler(30.0), threading.Lock(), telemetry,
                        on_row=recorded.append,
                        on_pose=lambda row, flags, size: seen.append((row, flags, size)))
    worker.start()
    frame = np.zeros((90, 160, 3), np.uint8)
    import time
    for index in (0, 5, 10):
        worker.submit(frame, index, index / 30.0)
        time.sleep(0.05)
    deadline = time.monotonic() + 2.0
    while len(seen) < 3 and time.monotonic() < deadline:
        time.sleep(0.02)
    worker.stopping.set()
    worker.join(timeout=1.0)

    assert [row["frame"] for row, _, _ in seen] == [0, 5, 10]
    assert all(size == (160, 90) for _, _, size in seen)
    assert seen[0][1] == {} and seen[0][0]["keypoints"]["left_hip"] == [40.0, 30.0, 0.9]
    assert "cuda hiccup" in seen[1][1]["error"] and seen[1][0]["keypoints"] is None
    # The last posed row had no body: handed over as it is, keypoint-less.
    assert seen[2][1] == {} and seen[2][0]["keypoints"] is None
    # The capture saw the same three rows, wall clock attached.
    assert [row["frame"] for row in recorded] == [0, 5, 10]


def test_named_runs_get_their_own_capture_dir():
    from producer import capture_dir

    assert capture_dir("/tmp/capture", "") == Path("/tmp/capture")
    assert capture_dir("/tmp/capture", "session-file-1") == Path(
        "/tmp/capture/session-file-1")
    for bad in ("../escape", "a/b", "-dash-first", "x" * 65, "sp ace"):
        with pytest.raises(ValueError):
            capture_dir("/tmp/capture", bad)


def test_a_broken_row_sink_is_counted_never_raised():
    import time

    class Pose:
        def step(self, rgb, index, at_s):
            return {"frame": index, "atS": round(at_s, 4), "keypoints": None}

    telemetry = Telemetry()
    assembler = RowAssembler(30.0)

    def sink(_row):
        raise OSError("disk full")

    worker = PoseWorker(Pose(), assembler, threading.Lock(), telemetry,
                        on_row=sink)
    frame = np.zeros((8, 8, 3), np.uint8)
    for index in range(0, 40, 5):
        worker.submit(frame, index, index / 30.0)
    worker.start()
    deadline = time.monotonic() + 2.0
    while (telemetry.snapshot()["counters"].get("poseRowSinkErrors", 0) < 8
           and time.monotonic() < deadline):
        time.sleep(0.02)
    worker.stopping.set()
    worker.join(timeout=1.0)
    counters = telemetry.snapshot()["counters"]
    assert counters["poseDropped"] >= 6
    assert counters["poseRowSinkErrors"] == 8, (
        "every row - posed or dropped - met the broken sink, none raised")
    assert assembler.clock_s is not None


def test_telemetry_snapshot_carries_stages_and_boot_phases():
    telemetry = Telemetry()
    with telemetry.time_stage("pose"):
        pass
    telemetry.count("framesIn", 3)
    telemetry.gauge("realtimeFactor", 1.25)
    import time
    telemetry.boot_phase("weights", time.monotonic() - 0.05)
    snap = telemetry.snapshot()
    assert snap["stagesMs"]["pose"]["n"] == 1
    assert snap["counters"]["framesIn"] == 3
    assert snap["gauges"]["realtimeFactor"] == 1.25
    assert snap["bootMs"]["weights"] >= 45.0
    assert "pose=" in telemetry.log_line()


def test_classify_requests_reach_the_audio_stage_or_are_refused():
    """The analysis may ask for a span of audio to be measured; the request
    goes to the audio thread and nowhere else, and a session without an
    audio stage answers with an error rather than silence."""
    class Sink:
        def __init__(self):
            self.items = []

        def send(self, message):
            self.items.append(message)

        request = send

    session = Session.__new__(Session)
    session.analysis = Sink()
    session.audio = None
    request = {"kind": "classify", "id": 3, "fromS": 1.0, "toS": 1.5}
    session._on_analysis(request)
    assert session.analysis.items == [
        {"kind": "segment", "id": 3, "error": "no-audio"}]
    session.audio = Sink()
    session._on_analysis(request)
    assert session.audio.items == [request]
    assert len(session.analysis.items) == 1


def test_hud_lines_from_the_analysis_are_accepted_and_not_drawn():
    """The `hud` message stays in the protocol (analysis/protocol.md) but
    the view carries no lettering any more: the overlay is never told."""
    class Overlay:
        def __init__(self):
            self.context = []

        def offer_context(self, kind, body):
            self.context.append((kind, body))

    session = Session.__new__(Session)
    session.overlay = Overlay()
    session._on_analysis({"kind": "hud", "lines": ["calibration ready", "rate 12.0/min"]})
    session._on_analysis({"kind": "hud", "lines": "not a list"})
    session._on_analysis({"kind": "hud"})
    assert session.overlay.context == []


def test_face_frames_from_the_analysis_go_to_the_poster_alone():
    """A `face` message (analysis/protocol.md) is for the user's display:
    it reaches the trainer through the poster's face slot and nothing
    else, not the capture, not the record, not the session's events."""
    class Poster:
        def __init__(self):
            self.readings = []
            self.frames = []

        def post(self, body):
            self.readings.append(body)

        def post_face(self, body):
            self.frames.append(body)

    class Capture:
        def __init__(self):
            self.calls = []

        def __getattr__(self, name):
            def note(*args, **kwargs):
                self.calls.append(name)
            return note

    class Telemetry:
        def __init__(self):
            self.events = []

        def emit(self, kind, body):
            self.events.append(kind)

        def count(self, *_):
            pass

    session = Session.__new__(Session)
    session.poster = Poster()
    session.capture = Capture()
    session.telemetry = Telemetry()
    frame = {"atS": 41.7, "present": True, "confidence": 0.97,
             "baselineReady": True, "channels": {"jawOpen": 12.0}}
    session._on_analysis({"kind": "face", "body": frame})
    session._on_analysis({"kind": "face", "body": "not a frame"})
    session._on_analysis({"kind": "face"})
    assert session.poster.frames == [frame]
    assert session.poster.readings == []
    assert session.capture.calls == []
    assert session.telemetry.events == []
    # without a poster the frames go nowhere, quietly
    session.poster = None
    session._on_analysis({"kind": "face", "body": frame})
    assert session.capture.calls == []


def test_a_request_may_only_name_files_under_the_mount():
    """/produce takes a `track` path from the query; it must not reach
    anything but the bucket mount, however it is spelled."""
    root = MOUNT_ROOT
    assert mounted_path(f"{root}/runs/ref-x/poses.jsonl") == (
        f"{root}/runs/ref-x/poses.jsonl")
    assert mounted_path(f"{root}/runs/a/../b") == f"{root}/runs/b"
    assert mounted_path(f"{root}/../etc/passwd") is None
    assert mounted_path(root) is None
    assert mounted_path(f"{root}extra/x") is None
    assert mounted_path("/etc/passwd") is None
    assert mounted_path("relative/poses.jsonl") is None


def test_the_descriptor_queue_keeps_its_last_slots_for_the_6fps_grid():
    # A frame on the grid (every fifth) goes in while there is any room; the
    # others stop at the reserve, so under load the 30 fps pairs thin first
    # and the 6 fps series the analysis's state path is laid on stays whole
    # (2026-09-16 it arrived at a fifth of its density).
    import producer

    depth, reserve = producer.DESCRIPTORS_QUEUE_DEPTH, producer.DESCRIPTORS_GRID_RESERVE
    assert 0 < reserve < depth
    for queued in range(depth - reserve):
        assert producer.descriptors_admit(1, queued) and producer.descriptors_admit(5, queued)
    for queued in range(depth - reserve, depth):
        assert not producer.descriptors_admit(1, queued), queued
        assert not producer.descriptors_admit(7, queued), queued
        assert producer.descriptors_admit(0, queued) and producer.descriptors_admit(10, queued), queued
    assert not producer.descriptors_admit(10, depth), "full outright: the grid frame is lost too"
    assert not producer.descriptors_admit(10, depth + 1)
    assert producer.descriptors_admit(3, 0, depth=4, reserve=1) and not producer.descriptors_admit(3, 3, depth=4, reserve=1)


def test_the_descriptor_queue_holds_about_a_second_of_frames():
    # A full queue is how late its newest frame leaves, and every row
    # after it: the bound keeps a stage that falls behind short of frames
    # rather than seconds behind the stream. A little over a second holds
    # the bunches the pose decisions release (a bridge is at most a third
    # of a second of frames), and the grid keeps a second of its own.
    import producer

    depth, reserve = producer.DESCRIPTORS_QUEUE_DEPTH, producer.DESCRIPTORS_GRID_RESERVE
    assert 1.0 <= depth / producer.FPS <= 1.5
    assert depth - reserve >= producer.FPS, "a second of 30 fps frames before any is refused"
    assert reserve == producer.FPS // producer.FRAMES_PER_POSE, "and a second of the 6 fps grid after"
    assert depth - reserve >= 2 * int(0.35 * producer.FPS + 1), "room for two bridged bunches"


def test_the_observer_reports_how_far_behind_the_stream_it_runs():
    class Step:
        def step(self, row, image):
            return None, None

    sent = []
    session = Session.__new__(Session)
    session.telemetry = Telemetry()
    session.descriptors = Step()
    session._to_analysis = sent.append
    session.stream_at_s = None
    session._observe([({"frame": 3, "atS": 0.1, "keypoints": None}, None)])
    assert "descriptorsLagS" not in session.telemetry.snapshot()["gauges"]
    session.stream_at_s = 2.5
    session._observe([({"frame": 60, "atS": 2.0, "keypoints": None}, None)])
    snapshot = session.telemetry.snapshot()
    assert snapshot["gauges"]["descriptorsLagS"] == 0.5
    assert snapshot["stagesMs"]["descriptors"]["n"] == 2
    assert [m["frame"] for m in sent] == [3, 60] and sent[1]["fast"] is None


def test_the_observer_hands_over_what_is_waiting_in_one_batch():
    """A frame alone goes alone. Frames that piled up while the thread
    waited go together, up to a batch, in the order they were decided, and
    each still leaves as its own `frame` message with its own lag."""
    import queue as queues

    import producer

    class Steps:
        def __init__(self):
            self.batches = []

        def steps(self, frames):
            self.batches.append([row["frame"] for row, _ in frames])
            return [(None, None)] * len(frames)

    sent = []
    session = Session.__new__(Session)
    session.telemetry = Telemetry()
    session.descriptors = Steps()
    session._to_analysis = sent.append
    session.stream_at_s = 4.0
    work: queues.Queue = queues.Queue()
    count = producer.DESCRIPTORS_BATCH + 3
    for frame in range(count):
        work.put(({"frame": frame, "atS": round(frame / 30.0, 4), "keypoints": None}, None))
    work.put(None)
    session._observe_loop(work)
    assert session.descriptors.batches == [list(range(producer.DESCRIPTORS_BATCH)),
                                           list(range(producer.DESCRIPTORS_BATCH, count))]
    assert [m["frame"] for m in sent] == list(range(count))
    snapshot = session.telemetry.snapshot()
    assert snapshot["stagesMs"]["descriptors"]["n"] == count
    assert snapshot["gauges"]["descriptorsBatch"] == 3
    assert snapshot["gauges"]["descriptorsLagS"] == round(4.0 - (count - 1) / 30.0, 3)
    # One at a time when nothing else is waiting, and a batch that fails is
    # counted by its frames and survived.
    session.descriptors = Steps()
    alone: queues.Queue = queues.Queue()
    alone.put(({"frame": 99, "atS": 3.3, "keypoints": None}, None))
    alone.put(None)
    session._observe_loop(alone)
    assert session.descriptors.batches == [[99]]

    class Broken:
        def steps(self, frames):
            raise RuntimeError("no")

    session.descriptors = Broken()
    again: queues.Queue = queues.Queue()
    for frame in (1, 2):
        again.put(({"frame": frame, "atS": frame / 30.0, "keypoints": None}, None))
    again.put(None)
    session._observe_loop(again)
    assert session.telemetry.snapshot()["counters"]["descriptorErrors"] == 2
