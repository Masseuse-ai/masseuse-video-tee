"""The descriptor bench: that it offers frames the way the producer does
and accounts for every one. What it measures on a given machine is its
own to say (`python workload/pixel/descriptor_bench.py`); no time is
asserted here.
"""

from __future__ import annotations

import sys
from pathlib import Path

WORKLOAD = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKLOAD / "pixel"))
sys.path.insert(0, str(WORKLOAD / "producer"))

import descriptor_bench  # noqa: E402
import descriptor_process  # noqa: E402
import motion  # noqa: E402


def test_the_bench_queues_frames_by_the_producers_rule():
    import producer

    assert descriptor_bench.QUEUE_DEPTH == producer.DESCRIPTORS_QUEUE_DEPTH
    assert descriptor_bench.GRID_RESERVE == producer.DESCRIPTORS_GRID_RESERVE
    assert descriptor_bench.FPS == producer.FPS
    assert producer.DESCRIPTORS_BATCH == descriptor_process.MAX_BATCH
    for frame in range(12):
        for queued in range(producer.DESCRIPTORS_QUEUE_DEPTH + 2):
            assert descriptor_bench.admit(frame, queued) == producer.descriptors_admit(frame, queued)


def test_the_scene_is_one_the_descriptors_can_be_measured_on():
    frames = descriptor_bench.scene(640, 360, count=8)
    worker = motion.DescriptorWorker()
    try:
        out = [worker.step({"frame": index, "atS": index / 30.0, "keypoints": keypoints}, image)
               for index, (keypoints, image) in enumerate(frames)]
    finally:
        worker.close()
    assert all(image.shape == (360, 640) for _, image in frames)
    assert out[0] == (None, None)
    assert all(fast is not None for fast, _ in out[1:])
    assert out[5][1] is not None, "the 6 fps pair, five frames on"
    # The surface moves and the figure sways: the flow is not nothing.
    assert any(abs(fast.region_axial_flow) > 1e-3 for fast, _ in out[1:])


def test_a_run_accounts_for_every_frame_on_both_paths():
    lines = []
    # The thread beside nothing (beside a busy thread it takes as long as
    # that thread lets it), the process beside nothing and beside one.
    rows = descriptor_bench.run(seconds=1.0, busy=(0,), size=(320, 180),
                                paths=("thread",), log=lines.append)
    rows += descriptor_bench.run(seconds=1.0, busy=(0, 1), size=(320, 180),
                                 paths=("process",), log=lines.append)
    assert [(row["path"], row["busy"]) for row in rows] == [
        ("thread", 0), ("process", 0), ("process", 1)]
    assert len(lines) == 3 and all(line.startswith("descriptorBench path=") for line in lines)
    for row in rows:
        assert row["offered"] == 30 and row["size"] == [320, 180]
        assert row["measured"] + row["shed"] == row["offered"]
        assert row["shedGrid"] <= row["shed"]
        assert row["fastRows"] <= row["measured"] and row["slowRows"] <= row["measured"] // 5 + 1
        assert row["stepMs"] is not None and row["lagMs"]["p50"] <= row["lagMs"]["max"]
        assert 1 <= row["largestBatch"] <= descriptor_process.MAX_BATCH
        if row["path"] == "process":
            # Measured by the child, each frame with its own time there.
            assert row["restarts"] == 0 and row["inThread"] == 0
            assert row["computeMs"] is not None
        else:
            assert row["computeMs"] is None and row["largestBatch"] == 1


def test_the_command_line_names_its_counts_and_size(capsys):
    assert descriptor_bench.main(["--seconds", "0.5", "--busy", "0", "--size", "320x180",
                                  "--path", "process"]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1 and out[0].startswith("descriptorBench path=process busy=0 offered=15 ")
    assert descriptor_bench._size("1920x1080") == (1920, 1080)
