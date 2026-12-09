"""Whether the descriptor stage holds the frame rate beside a busy producer.

The stage has a thirtieth of a second for each frame. Its arithmetic takes
a third of that; what it could not afford, run on a thread of the
producer, was the wait for the interpreter's lock between each of its
short calls, behind the producer's other threads. This bench measures that
directly, away from any stream: frames of a moving synthetic surface are
offered at the frame rate through the producer's queue rule to one
consumer, while a number of threads of this process do nothing but hold
the interpreter (the worst a neighbour can be: a real one spends most of
its time outside it). The consumer is the worker on a thread of this
process (`thread`), or the worker's process (`process`,
`descriptor_process.DescriptorProcess`), handed what is waiting a batch at
a time, which is how the producer runs it.

For each it prints one `descriptorBench` line: frames offered, measured
and refused by the full queue, the rate held, a frame's share of its
step's time as the consumer saw it and, for the process, the child's own
time inside it, the largest batch, and how far behind its frame each
result came back.

    python descriptor_bench.py                       # 0, 1 and 2 busy threads
    python descriptor_bench.py --busy 0,1,2,4 --seconds 20 --size 1920x1080

Nothing here reads a stream or a model; the frames are noise.
"""

from __future__ import annotations

import argparse
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from descriptor_process import MAX_BATCH, DescriptorProcess  # noqa: E402
from motion import FRAMES_PER_POSE, DescriptorWorker  # noqa: E402

FPS = 30.0
# The producer's queue (producer.DESCRIPTORS_QUEUE_DEPTH and
# DESCRIPTORS_GRID_RESERVE; a test holds these to them).
QUEUE_DEPTH = 36
GRID_RESERVE = 6
DEFAULT_SECONDS = 8.0
DEFAULT_BUSY = (0, 1, 2)
DEFAULT_SIZE = (1280, 720)
# Frames generated once and offered round and round.
SCENE_FRAMES = 60


def scene(width: int, height: int, count: int = SCENE_FRAMES, seed: int = 5
          ) -> list[tuple[dict, np.ndarray]]:
    """`count` (keypoints, luma) of a textured surface sliding under a
    figure whose hips and knees sway, sized to the frame."""
    rng = np.random.default_rng(seed)
    noise = rng.integers(0, 255, size=(height + 80, width + 80), dtype=np.uint8)
    base = cv2.normalize(cv2.GaussianBlur(noise, (0, 0), 3.0), None, 20, 235,
                         cv2.NORM_MINMAX)
    cx, cy, unit = width / 2.0, height * 0.42, height / 4.5
    frames = []
    for index in range(count):
        phase = 2 * np.pi * index / count
        dx, dy = int(8 * np.sin(phase)) + 40, int(6 * np.cos(phase)) + 40
        image = np.ascontiguousarray(base[dy:dy + height, dx:dx + width])
        sway = 0.02 * unit * np.sin(2 * phase)
        keypoints = {
            "left_hip": [cx - 0.5 * unit + sway, cy + sway / 2, 0.9],
            "right_hip": [cx + 0.5 * unit - sway, cy, 0.9],
            "left_knee": [cx - 0.56 * unit, cy + 1.4 * unit + 2 * sway, 0.8],
            "right_knee": [cx + 0.57 * unit, cy + 1.4 * unit, 0.8],
        }
        frames.append((keypoints, image))
    return frames


def admit(frame: int, queued: int, depth: int = QUEUE_DEPTH,
          reserve: int = GRID_RESERVE) -> bool:
    """The producer's rule: a frame of the 6 fps grid while there is any
    room, any other while the reserve is untouched."""
    if frame % FRAMES_PER_POSE == 0:
        return queued < depth
    return queued < depth - reserve


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(round(q * (len(ordered) - 1))))]


class _Times:
    """What the descriptor process reports of itself, kept for the row."""

    def __init__(self):
        self.compute_ms: list[float] = []
        self.counts: dict[str, int] = {}

    def observe(self, stage: str, seconds: float) -> None:
        if stage == "descriptorsCompute":
            self.compute_ms.append(seconds * 1000.0)

    def count(self, name: str, by: int = 1) -> None:
        self.counts[name] = self.counts.get(name, 0) + by


def _spin(stop: threading.Event) -> None:
    """A thread that only ever wants the interpreter."""
    total = 0
    while not stop.is_set():
        for value in range(2000):
            total += value * value
    del total


def run_one(consumer, frames: list, *, seconds: float, busy: int,
            fps: float = FPS, depth: int = QUEUE_DEPTH,
            reserve: int = GRID_RESERVE) -> dict:
    """Offer `seconds` of frames at `fps` to `consumer.step` through the
    queue, beside `busy` spinning threads; what came of them."""
    work: queue.Queue = queue.Queue(maxsize=depth)
    stop = threading.Event()
    steps_ms: list[float] = []
    lags_ms: list[float] = []
    counts = {"measured": 0, "fast": 0, "slow": 0, "batch": 0}
    times = _Times()
    if hasattr(consumer, "telemetry"):
        consumer.telemetry = times
    steps = getattr(consumer, "steps", None)

    def observe() -> None:
        # The producer's observer: what is waiting goes together, up to a
        # batch, when the consumer takes batches.
        ended = False
        while not ended:
            items = [work.get()]
            while (steps is not None and items[-1] is not None
                   and len(items) < MAX_BATCH):
                try:
                    items.append(work.get_nowait())
                except queue.Empty:
                    break
            if items[-1] is None:
                ended = True
                items.pop()
            if not items:
                continue
            started = time.perf_counter()
            if steps is not None:
                measured = steps([(row, image) for row, image, _ in items])
            else:
                measured = [consumer.step(row, image) for row, image, _ in items]
            done = time.perf_counter()
            counts["batch"] = max(counts["batch"], len(items))
            for (_, _, offered), (fast, slow) in zip(items, measured):
                steps_ms.append((done - started) * 1000.0 / len(items))
                lags_ms.append((done - offered) * 1000.0)
                counts["measured"] += 1
                counts["fast"] += fast is not None
                counts["slow"] += slow is not None

    spinners = [threading.Thread(target=_spin, args=(stop,), daemon=True)
                for _ in range(busy)]
    observer = threading.Thread(target=observe, daemon=True)
    for thread in (*spinners, observer):
        thread.start()
    total = int(round(seconds * fps))
    shed = shed_grid = 0
    began = time.perf_counter()
    for index in range(total):
        due = began + index / fps
        wait = due - time.perf_counter()
        if wait > 0:
            time.sleep(wait)
        keypoints, image = frames[index % len(frames)]
        row = {"frame": index, "atS": round(index / fps, 4),
               "keypoints": keypoints}
        if not admit(index, work.qsize(), depth, reserve):
            shed += 1
            shed_grid += index % FRAMES_PER_POSE == 0
            continue
        try:
            work.put_nowait((row, image, time.perf_counter()))
        except queue.Full:
            shed += 1
            shed_grid += index % FRAMES_PER_POSE == 0
    offered_s = time.perf_counter() - began
    work.put(None)
    observer.join()
    stop.set()
    for thread in spinners:
        thread.join()

    def spread(values: list[float]) -> dict | None:
        if not values:
            return None
        return {"p50": round(_percentile(values, 0.5), 2),
                "p95": round(_percentile(values, 0.95), 2),
                "max": round(max(values), 2)}

    return {
        "busy": busy, "fps": fps, "seconds": round(offered_s, 2),
        "offered": total, "measured": counts["measured"],
        "shed": shed, "shedGrid": shed_grid,
        "fastRows": counts["fast"], "slowRows": counts["slow"],
        "rate": round(counts["measured"] / offered_s, 2) if offered_s else 0.0,
        "stepMs": spread(steps_ms), "computeMs": spread(times.compute_ms),
        "lagMs": spread(lags_ms), "largestBatch": counts["batch"],
        "restarts": times.counts.get("descriptorProcessRestarts", 0),
        "inThread": times.counts.get("descriptorsInThread", 0),
        # Every frame measured, and none of them a second late.
        "holds": shed == 0 and bool(lags_ms) and max(lags_ms) < 1000.0,
    }


def _format(path: str, row: dict) -> str:
    def three(spread: dict | None) -> str:
        return ("-" if spread is None
                else f"{spread['p50']:.1f}/{spread['p95']:.1f}/{spread['max']:.1f}")

    return (f"descriptorBench path={path} busy={row['busy']} "
            f"offered={row['offered']} measured={row['measured']} "
            f"shed={row['shed']} shedGrid={row['shedGrid']} "
            f"rate={row['rate']:.1f}/s fastRows={row['fastRows']} "
            f"slowRows={row['slowRows']} stepMs={three(row['stepMs'])} "
            f"computeMs={three(row['computeMs'])} "
            f"largestBatch={row['largestBatch']} lagMs={three(row['lagMs'])} "
            f"holds={'yes' if row['holds'] else 'no'}")


def run(*, seconds: float = DEFAULT_SECONDS, busy=DEFAULT_BUSY,
        size=DEFAULT_SIZE, paths=("thread", "process"), log=print) -> list[dict]:
    """Every path beside every count of busy threads; the rows, printed as
    they come."""
    frames = scene(*size)
    rows = []
    for path in paths:
        for count in busy:
            consumer = DescriptorWorker() if path == "thread" else DescriptorProcess()
            try:
                # One pass unmeasured: the first calls pay for their imports
                # and the child for its start.
                for index in range(5):
                    consumer.step({"frame": index, "atS": index / FPS,
                                   "keypoints": frames[index][0]}, frames[index][1])
                consumer.reset()
                row = run_one(consumer, frames, seconds=seconds, busy=count)
            finally:
                consumer.close()
            row["path"] = path
            row["size"] = list(size)
            rows.append(row)
            log(_format(path, row))
    return rows


def _size(text: str) -> tuple[int, int]:
    width, _, height = text.lower().partition("x")
    return int(width), int(height)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS)
    parser.add_argument("--busy", default=",".join(str(n) for n in DEFAULT_BUSY),
                        help="counts of busy threads to measure beside, comma-separated")
    parser.add_argument("--size", type=_size, default=DEFAULT_SIZE,
                        help="the frame, WIDTHxHEIGHT")
    parser.add_argument("--path", choices=("thread", "process", "both"), default="both")
    args = parser.parse_args(argv)
    busy = [int(token) for token in args.busy.split(",") if token.strip().isdigit()]
    paths = ("thread", "process") if args.path == "both" else (args.path,)
    run(seconds=args.seconds, busy=busy, size=args.size, paths=paths)
    return 0


if __name__ == "__main__":
    sys.exit(main())
