"""The descriptor arithmetic, side by side and in a process of its own.

Two changes of form, held to no change of number. `DescriptorWorker` warps
a frame's patches once for both cadences and measures its flow fields side
by side; `DescriptorProcess` runs that worker in a child process and gives
back its `as_json()`. Both are compared, to the last bit of every float,
with the arithmetic written the way it stood before: each cadence warping
for itself and measuring one flow field after another (`ReferenceWorker`
below, built from the module's own public pieces).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

WORKLOAD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKLOAD / "pixel"))
sys.path.insert(0, str(WORKLOAD / "producer"))

import descriptor_process  # noqa: E402
import motion  # noqa: E402
from telemetry import Telemetry  # noqa: E402


class ReferenceWorker:
    """The per-pair arithmetic one cadence at a time, one field at a time."""

    def __init__(self):
        self.fast = motion._PairState(30.0)
        self.slow = motion._PairState(30.0 / motion.FRAMES_PER_POSE)

    @staticmethod
    def _measure(state, row, image, stride):
        frame = motion.frame_of(row)
        if frame is None or image is None:
            state.frame = -(10 ** 9)
            state.patch = state.strip = state.control = None
            return None
        patch = motion.region_patch(image, frame)
        current = motion.strip(image, frame)
        sharp = motion.strip(image, frame,
                             smooth_hip_widths=motion.VALLEY_SHARP_HIP_WIDTHS)
        valley, axis = state.midline.update(current, sharp)
        control = motion.strip(image, frame,
                               lateral_offset=motion.CONTROL_LATERAL)
        sample = None
        if state.patch is not None and row["frame"] == state.frame + stride:
            registered = cv2.calcOpticalFlowFarneback(
                state.patch, patch, None, *motion.FLOW_PARAMS)
            sample = motion.MotionSample(
                at_s=float(row["atS"]),
                strip=motion.describe(
                    current, state.strip, control=control,
                    previous_control=state.control, at_s=float(row["atS"]),
                    midline_valley=valley, midline_axis=axis),
                region_axial_flow=float(registered[..., 1].mean()))
        state.frame = row["frame"]
        state.patch, state.strip, state.control = patch, current, control
        return sample

    def step(self, row, image):
        fast = self._measure(self.fast, row, image, 1)
        slow = None
        if row["frame"] % motion.FRAMES_PER_POSE == 0:
            slow = self._measure(self.slow, row, image,
                                 motion.FRAMES_PER_POSE)
        return fast, slow


# Where the scene's pairs break: two rows the model lost, and one jump in
# the frame index (a pause in the stream).
LOST = (26, 27)
JUMP_AT = 60


def scene(count: int, height: int = 360, width: int = 640, seed: int = 5):
    """`count` frames of a textured surface sliding under a figure whose
    hips and knees sway: (row, luma) as the producer hands them over. A
    shorter scene is the start of a longer one."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=(height + 80, width + 80), dtype=np.uint8)
    base = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3.0), None, 20, 235,
                         cv2.NORM_MINMAX)
    for index in range(count):
        dx = int(8 * np.sin(index / 9.0)) + 40
        dy = int(6 * np.cos(index / 7.0)) + 40
        image = np.ascontiguousarray(base[dy:dy + height, dx:dx + width])
        sway = 1.5 * np.sin(index / 5.0)
        keypoints = {
            "left_hip": [280 + sway, 150 + sway / 2, 0.9],
            "right_hip": [360 - sway, 152, 0.9],
            "left_knee": [270, 260 + 2 * sway, 0.8],
            "right_knee": [371, 262, 0.8],
            "nose": [320, 40, 0.9],
        }
        frame = index + (7 if index >= JUMP_AT else 0)
        yield ({"frame": frame, "atS": round(frame / 30.0, 4),
                "keypoints": None if index in LOST else keypoints}, image)


def text(sample) -> str:
    """A sample's numbers as their exact text: two samples are the same to
    the bit when this is (a NaN equals a NaN here, and -0.0 is not 0.0)."""
    return json.dumps(sample.as_json() if sample is not None else None)


def run(worker, count: int = 80) -> list[tuple[str, str]]:
    return [tuple(text(sample) for sample in worker.step(row, image))
            for row, image in scene(count)]


@pytest.fixture(scope="module")
def reference() -> list[tuple[str, str]]:
    rows = run(ReferenceWorker())
    fast = [f for f, _ in rows if f != "null"]
    slow = [s for _, s in rows if s != "null"]
    # The scene exercises what it says: most pairs measured, the 6 fps
    # pairs among them, the breaks really broken.
    assert len(fast) >= 70 and len(slow) >= 10
    assert rows[0] == ("null", "null")
    assert rows[LOST[0]] == ("null", "null") and rows[LOST[1]] == ("null", "null")
    assert rows[LOST[1] + 1][0] == "null", "the pair after a lost row is not consecutive"
    assert rows[JUMP_AT][0] == "null", "nor the pair across a jump in the frame index"
    return rows


@pytest.mark.parametrize("flow_threads", [motion.FLOW_THREADS, 2, 1])
def test_shared_warps_and_side_by_side_flows_give_the_same_numbers(reference, flow_threads):
    worker = motion.DescriptorWorker(flow_threads=flow_threads)
    try:
        assert run(worker) == reference
        # And again from a reset, as the next session finds it.
        worker.reset()
        assert run(worker) == reference
    finally:
        worker.close()


def test_a_frame_of_the_grid_is_warped_once_for_both_cadences(monkeypatch):
    calls = {"patch": 0, "strip": 0}
    region_patch, strip = motion.region_patch, motion.strip

    def counted_patch(*args, **kwargs):
        calls["patch"] += 1
        return region_patch(*args, **kwargs)

    def counted_strip(*args, **kwargs):
        calls["strip"] += 1
        return strip(*args, **kwargs)

    monkeypatch.setattr(motion, "region_patch", counted_patch)
    monkeypatch.setattr(motion, "strip", counted_strip)
    worker = motion.DescriptorWorker()
    frames = list(scene(10))
    for row, image in frames:
        worker.step(row, image)
    worker.close()
    # One hip-region patch and three strips (the strip, its sharp copy and
    # the control) a frame, on the 6 fps grid as off it.
    assert calls == {"patch": len(frames), "strip": 3 * len(frames)}


def test_describe_measures_the_fields_it_is_not_given():
    (_, first), (_, second) = list(scene(2))
    row = {"frame": 0, "atS": 0.0,
           "keypoints": {"left_hip": [280, 150, 0.9], "right_hip": [360, 152, 0.9],
                         "left_knee": [270, 260, 0.8], "right_knee": [371, 262, 0.8]}}
    frame = motion.frame_of(row)
    before, after = motion.strip(first, frame), motion.strip(second, frame)
    control_before = motion.strip(first, frame, lateral_offset=motion.CONTROL_LATERAL)
    control_after = motion.strip(second, frame, lateral_offset=motion.CONTROL_LATERAL)
    measured = motion.describe(after, before, control=control_after,
                               previous_control=control_before)
    given = motion.describe(
        after, before, control=control_after, previous_control=control_before,
        flow=motion.flow_between(before, after),
        control_flow=motion.flow_between(control_before, control_after))
    assert json.dumps(measured.as_json()) == json.dumps(given.as_json())
    assert measured.rigid is not None and measured.control_rigid is not None


# -- the process ------------------------------------------------------------------

@pytest.fixture()
def process():
    telemetry = Telemetry()
    child = descriptor_process.DescriptorProcess(telemetry=telemetry)
    yield child, telemetry
    child.close()


def test_the_process_gives_the_workers_numbers_to_the_bit(reference, process):
    child, telemetry = process
    assert not child.in_process and child.pid not in (None, os.getpid())
    assert run(child) == reference
    snapshot = telemetry.snapshot()
    # The child's own time for each step is reported beside the round trip.
    assert snapshot["stagesMs"]["descriptorsCompute"]["n"] == len(reference)
    assert child.compute_ms is not None and child.compute_ms > 0
    assert child.restarts == 0 and child.local_steps == 0
    assert "descriptorProcessRestarts" not in snapshot["counters"]


def test_a_reset_starts_the_next_stream_from_nothing(reference, process):
    child, _ = process
    first_pid = child.pid
    assert run(child, count=30) == reference[:30]
    child.reset()
    # The same child, with no previous frame and no fitted axis: the next
    # stream's numbers are a first stream's.
    assert child.pid == first_pid
    assert run(child) == reference


def test_a_row_without_a_pelvis_frame_sends_no_pixels(process, monkeypatch):
    child, _ = process
    sent = []
    real = descriptor_process._request

    def spy(header, planes):
        sent.append((header, [plane.shape for plane in planes]))
        return real(header, planes)

    monkeypatch.setattr(descriptor_process, "_request", spy)
    frames = list(scene(4))
    row, image = frames[0]
    assert child.step(row, image) == (None, None)
    assert child.step({**frames[1][0], "keypoints": None}, frames[1][1]) == (None, None)
    low = {name: [x, y, 0.1] for name, (x, y, _) in frames[2][0]["keypoints"].items()}
    assert child.step({**frames[2][0], "keypoints": low}, frames[2][1]) == (None, None)
    # The frame's number and time, the four points of the pelvis frame and
    # the luma; or, for a row no pelvis frame can be built from, no luma.
    assert sent[0] == ({"rows": [{"frame": row["frame"], "atS": row["atS"],
                                  "keypoints": {name: row["keypoints"][name]
                                                for name in descriptor_process.FRAME_KEYPOINTS}}],
                        "pixels": [True]}, [image.shape])
    assert sent[1][0]["rows"][0]["keypoints"] is None
    assert sent[1][0]["pixels"] == [False] and sent[1][1] == []
    assert set(sent[2][0]["rows"][0]["keypoints"]) == set(descriptor_process.FRAME_KEYPOINTS)
    assert sent[2][0]["pixels"] == [False] and sent[2][1] == []


def test_frames_sent_together_are_measured_as_one_by_one(reference, process, monkeypatch):
    child, telemetry = process
    writes = []
    real = descriptor_process._request

    def spy(header, planes):
        writes.append((len(header["rows"]), len(planes)))
        return real(header, planes)

    monkeypatch.setattr(descriptor_process, "_request", spy)
    frames = list(scene(80))
    out = []
    # In bunches of every size, as a pose row releases them: one write and
    # one reply each (the larger ones cut at a batch's length), lost rows
    # and the jump in the frame index inside them.
    sizes = [1, 3, 4, 2, 10, 5, 7, 8, 1, 9, 6, 3, 4, 17]
    assert sum(sizes) == len(frames)
    at = 0
    for size in sizes:
        out.extend(child.steps(frames[at:at + size]))
        at += size
    assert [tuple(text(sample) for sample in pair) for pair in out] == reference
    largest = descriptor_process.MAX_BATCH
    expected = [n for size in sizes
                for n in [largest] * (size // largest) + ([size % largest] if size % largest else [])]
    assert [rows for rows, _ in writes] == expected
    # The two lost rows travelled without their luma.
    assert sum(planes for _, planes in writes) == len(frames) - len(LOST)
    assert telemetry.snapshot()["stagesMs"]["descriptorsCompute"]["n"] == len(frames)
    assert child.steps([]) == []


def test_the_child_holds_no_frame_once_it_has_answered(monkeypatch):
    """The child's side of a request, run here where it can be looked at:
    when the reply is made, the planes the request brought are let go (it
    waits for the next request holding no frame), and what the worker kept
    for the next pair, the patches warped from the last frame, goes with a
    reset."""
    import gc
    import threading
    import weakref

    planes: list = []
    real = np.frombuffer

    def tracked(*args, **kwargs):
        array = real(*args, **kwargs)
        planes.append(weakref.ref(array))
        return array

    monkeypatch.setattr(descriptor_process.np, "frombuffer", tracked)
    worker = motion.DescriptorWorker()
    frames = [(descriptor_process.wire_row(row), image) for row, image in scene(4)]
    read_fd, write_fd = os.pipe()

    def ask(header, images):
        sender = threading.Thread(target=descriptor_process._write_all, args=(
            write_fd, descriptor_process._request(header, images)))
        sender.start()
        try:
            return descriptor_process._answer(worker, read_fd)
        finally:
            sender.join()

    try:
        answer = ask({"rows": [row for row, _ in frames],
                      "pixels": [True] * len(frames)},
                     [image for _, image in frames])
        assert [fast is not None for fast, _ in answer["results"]] == [False, True, True, True]
        gc.collect()
        assert len(planes) == len(frames) and all(ref() is None for ref in planes)
        kept = [weakref.ref(array) for array in
                (worker.fast.patch, worker.fast.strip, worker.fast.control)]
        assert all(ref() is not None for ref in kept)
        assert ask({"reset": True}, []) == {"reset": True}
        gc.collect()
        assert worker.fast.patch is None and all(ref() is None for ref in kept)
        # Bytes that are not a request are not answered.
        os.write(write_fd, descriptor_process.REQUEST.pack(b"NOPE", 0, 0, 0, 0))
        assert descriptor_process._answer(worker, read_fd) is None
    finally:
        os.close(read_fd)
        os.close(write_fd)
        worker.close()


def test_a_batch_is_cut_where_it_is_full():
    plane = np.zeros((4, 6), dtype=np.uint8)
    other = np.zeros((6, 4), dtype=np.uint8)
    rows = [({"frame": i}, plane) for i in range(descriptor_process.MAX_BATCH + 3)]
    cut = list(descriptor_process.DescriptorProcess._batches(rows))
    assert [len(batch) for batch in cut] == [descriptor_process.MAX_BATCH, 3]
    # A plane of another shape starts a batch of its own; a row with no
    # plane rides with whichever batch it falls in.
    mixed = [({"frame": 0}, plane), ({"frame": 1}, None), ({"frame": 2}, other),
             ({"frame": 3}, other), ({"frame": 4}, None), ({"frame": 5}, plane)]
    cut = list(descriptor_process.DescriptorProcess._batches(mixed))
    assert [[row["frame"] for row, _ in batch] for batch in cut] == [[0, 1], [2, 3, 4], [5]]
    # And luma past the batch's allowance goes in the next.
    big = np.zeros((1, descriptor_process.MAX_BATCH_BYTES // 2 + 1), dtype=np.uint8)
    cut = list(descriptor_process.DescriptorProcess._batches([({"frame": i}, big) for i in range(3)]))
    assert [len(batch) for batch in cut] == [1, 1, 1]
    assert list(descriptor_process.DescriptorProcess._batches([])) == []


def test_a_child_that_dies_is_replaced_and_counted(reference, process):
    child, telemetry = process
    frames = list(scene(30))
    for row, image in frames[:10]:
        child.step(row, image)
    gone = child.pid
    os.kill(gone, signal.SIGKILL)
    time.sleep(0.2)
    # The frame that finds it gone is measured by the new child: no sample
    # (it has no previous frame there), and the pairs go on from the next.
    assert child.step(*frames[10]) == (None, None)
    assert child.pid not in (None, gone) and not child.in_process
    after = [text(child.step(row, image)[0]) for row, image in frames[11:]]
    assert after == [f for f, _ in reference[11:30]]
    assert child.restarts == 1
    assert telemetry.snapshot()["counters"]["descriptorProcessRestarts"] == 1


def test_a_child_that_stops_answering_is_replaced(process):
    """The producer waits on the child in one write and one read, which
    nothing in its own thread can time: the watch ends a child that has
    had a request out too long, and the frames go to the next."""
    child, telemetry = process
    child.step_timeout_s = 0.5
    frames = list(scene(6))
    child.step(*frames[0])
    stuck = child.pid
    os.kill(stuck, signal.SIGSTOP)
    try:
        started = time.monotonic()
        out = child.steps(frames[1:4])
        assert 0.4 < time.monotonic() - started < 10.0
    finally:
        try:
            os.kill(stuck, signal.SIGKILL)
        except ProcessLookupError:
            pass
    assert child.pid != stuck and not child.in_process
    # The three frames were measured by the new child: the first has no
    # previous frame there, the others are pairs.
    assert out[0] == (None, None) and out[1][0] is not None and out[2][0] is not None
    fast, _ = child.step(*frames[4])
    assert fast is not None
    assert telemetry.snapshot()["counters"]["descriptorProcessRestarts"] == 1


def test_without_a_child_the_arithmetic_runs_in_the_calling_thread(reference):
    telemetry = Telemetry()
    child = descriptor_process.DescriptorProcess(
        telemetry=telemetry, command=[str(WORKLOAD / "no-such-interpreter")])
    try:
        assert child.in_process and child.pid is None
        assert run(child) == reference
        child.reset()
        assert run(child, count=20) == reference[:20]
    finally:
        child.close()
    counters = telemetry.snapshot()["counters"]
    assert counters["descriptorProcessFallbacks"] == 1
    assert counters["descriptorsInThread"] == len(reference) + 20
    assert child.local_steps == len(reference) + 20


def test_a_child_that_never_says_it_is_ready_is_not_waited_for():
    started = time.monotonic()
    child = descriptor_process.DescriptorProcess(
        command=[sys.executable, "-c", "import time; time.sleep(30)"],
        start_timeout_s=0.5)
    try:
        assert child.in_process
        assert time.monotonic() - started < 10.0
    finally:
        child.close()


def test_children_that_keep_dying_send_the_arithmetic_home(reference):
    """A child that starts and dies at its first frame, every time: after a
    few of them the producer stops starting more and measures in its own
    thread, and the stream is none the worse but for the frames it lost."""
    telemetry = Telemetry()
    script = ("import os, struct, json, sys\n"
              "body = json.dumps({'ready': True}).encode()\n"
              "os.write(1, struct.pack('<4sI', b'MVDR', len(body)) + body)\n"
              "os.read(0, 16)\n")
    child = descriptor_process.DescriptorProcess(
        telemetry=telemetry, command=[sys.executable, "-c", script])
    try:
        assert not child.in_process
        frames = list(scene(12))
        out = [child.step(row, image) for row, image in frames]
        assert child.in_process
        # Two frames went with the children; the third is the in-thread
        # worker's first, and every pair from then on is measured.
        assert out[:3] == [(None, None)] * 3
        home = ReferenceWorker()
        expected = [text(home.step(row, image)[0]) for row, image in frames[2:]]
        assert [text(fast) for fast, _ in out[2:]] == expected
        assert all(fast is not None for fast, _ in out[3:])
    finally:
        child.close()
    counters = telemetry.snapshot()["counters"]
    assert counters["descriptorProcessRestarts"] == descriptor_process.MAX_RESTARTS_IN_A_ROW + 1
    assert counters["descriptorProcessFallbacks"] == 1


def test_a_library_that_speaks_as_it_loads_does_not_stop_the_child(tmp_path, reference):
    """The child as the producer starts it (this file's script, `--serve`),
    beside a `motion` that prints to standard output while it is imported:
    the line goes to the log, the child still says it is ready, and the
    numbers are the worker's."""
    import shutil

    shutil.copy(WORKLOAD / "pixel" / "descriptor_process.py", tmp_path / "descriptor_process.py")
    (tmp_path / "motion.py").write_text(
        "import importlib.util, sys\n"
        "print('a line from a library as it loads', flush=True)\n"
        f"spec = importlib.util.spec_from_file_location('motion_real', {str(WORKLOAD / 'pixel' / 'motion.py')!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['motion_real'] = module\n"
        "spec.loader.exec_module(module)\n"
        "globals().update({name: getattr(module, name) for name in dir(module)\n"
        "                  if not name.startswith('__')})\n")
    child = descriptor_process.DescriptorProcess(
        command=[sys.executable, "-u", str(tmp_path / "descriptor_process.py"), "--serve"])
    try:
        assert not child.in_process and child.restarts == 0
        assert run(child, count=20) == reference[:20]
    finally:
        child.close()


def test_the_script_without_serve_says_what_it_is():
    import subprocess

    done = subprocess.run([sys.executable, str(WORKLOAD / "pixel" / "descriptor_process.py")],
                          capture_output=True, text=True, timeout=60)
    assert done.returncode == 2 and "process of its own" in done.stdout


def test_the_child_writes_nothing_but_replies_on_its_reply_pipe(tmp_path):
    """A library that prints must not corrupt the pipe: the child's
    standard output is pointed at its log before the first request."""
    script = tmp_path / "noisy.py"
    script.write_text(
        "import sys\n"
        f"sys.path.insert(0, {str(WORKLOAD / 'pixel')!r})\n"
        "import descriptor_process, motion\n"
        "step = motion.DescriptorWorker.step\n"
        "def noisy(self, row, image):\n"
        "    print('a line from a library')\n"
        "    return step(self, row, image)\n"
        "motion.DescriptorWorker.step = noisy\n"
        "sys.exit(descriptor_process.serve())\n")
    child = descriptor_process.DescriptorProcess(command=[sys.executable, "-u", str(script)])
    try:
        assert not child.in_process
        frames = list(scene(3))
        child.step(*frames[0])
        fast, _ = child.step(*frames[1])
        assert fast is not None and fast.as_json()["atS"] == frames[1][0]["atS"]
        assert child.restarts == 0
    finally:
        child.close()
