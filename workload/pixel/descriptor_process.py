"""The descriptor arithmetic in a process of its own.

`motion.DescriptorWorker.step` is a few hundred short calls into numpy and
OpenCV. Run on a thread of the producer, each of them hands the
interpreter's lock back and waits for it again, behind the decoder, the
view's renderer, the pose workers and the audio stages; the arithmetic
itself takes a third of a frame's time, and the waiting took the rest and
more. Here the same worker runs in a child process, where nothing else
wants the lock. The producer writes the frames it has waiting (their grey
planes and pose rows) down a pipe in one write and reads their descriptors
back in one reply: two waits for the lock a batch, however many frames are
in it, instead of hundreds a frame. A stage that is keeping up sends one
frame at a time; one that has fallen behind a busy producer finds more
waiting, sends them together, and catches up at the child's own pace.

The child is this file run as a script (`--serve`). It imports `motion`,
numpy and OpenCV and nothing else of the workload; it loads no model and
opens no socket and no file, and is started with no descriptor of the
producer's but the two pipes and the log. What it is given is what the
descriptors thread was given (a frame's luma and four keypoints of its
pose row), and what it gives back is `MotionSample.as_json()`, the numbers
the analysis protocol lists. It holds a frame for the length of its
request, keeps between frames what the worker always kept (the patches
warped from the frame before, which the next pair is measured against)
until the run ends (`reset`), and writes neither anywhere. It is the
producer's own process in every other respect: the same image, the same
user, started by the producer and gone with it (its input pipe closes).

`DescriptorProcess` is the producer's side, with `DescriptorWorker`'s
`step` contract, `(row, image) -> (fast, slow)`, each a sample with
`as_json()` or None, and `steps` for several frames in order. The numbers
are the worker's to the bit (the JSON text of a float is its shortest
exact form). One child serves the process's sessions in turn (`reset`
between them, as the pose model is reused). A child that dies, or has not
answered in STEP_TIMEOUT_S, is replaced and counted, and the frames that
found it gone are measured by the new one. Without a child (it cannot be
started, or will not stay up) the arithmetic runs in the calling thread as
it did before, and that is counted too.
"""

from __future__ import annotations

import json
import os
import select
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path


def _take_standard_output() -> int:
    """The child's replies go down the pipe it was started with as its
    standard output. That pipe is put aside under another number and
    standard output pointed at the log, so a line a library prints cannot
    land among the replies."""
    replies = os.dup(1)
    os.dup2(2, 1)
    return replies


# In the child, before the arithmetic's libraries are loaded: whatever
# they say as they load goes to the log too.
_REPLIES_FD = (_take_standard_output()
               if __name__ == "__main__" and "--serve" in sys.argv[1:] else None)

import numpy as np  # noqa: E402

from motion import DescriptorWorker, frame_of  # noqa: E402

# A request: magic, the header's length, the planes' rows and columns and
# how many planes follow; then the header (JSON) and each plane, rows x
# columns bytes of luma. The header is `{"rows": [...], "pixels": [...]}`
# (the pose rows in frame order, and which of them a plane follows for) or
# `{"reset": true}`.
REQUEST = struct.Struct("<4sIIII")
REQUEST_MAGIC = b"MVDQ"
# A reply: magic, the body's length, then the body (JSON):
# `{"results": [[fast, slow], ...], "computeMs": [...]}`, one entry a row.
REPLY = struct.Struct("<4sI")
REPLY_MAGIC = b"MVDR"

# The keypoints the pelvis frame is built from (`motion.frame_of`): all of
# the pose row that crosses the pipe.
FRAME_KEYPOINTS = ("left_hip", "right_hip", "left_knee", "right_knee")

# The most frames sent in one write, and the most luma: a batch is
# measured whole before any of it comes back, so its size is how late its
# first frame can be made by its last.
MAX_BATCH = 8
MAX_BATCH_BYTES = 48 << 20
# How long the child has to say it is up, and to answer a batch. A frame
# takes some tens of milliseconds; a child that has not answered in this
# long is not going to.
START_TIMEOUT_S = 20.0
STEP_TIMEOUT_S = 5.0
# A child replaced this many times in a row without one answer between is
# not worth starting again: the arithmetic goes back to the calling thread.
MAX_RESTARTS_IN_A_ROW = 3
# Linux: ask for a pipe that takes a frame's luma at once.
PIPE_BYTES = 1 << 20
F_SETPIPE_SZ = 1031


class ChildGone(Exception):
    """The child closed its pipe, wrote something that is not a reply, or
    did not answer in time."""


class WireSample:
    """One cadence's descriptors as they came back: `MotionSample`'s
    `as_json()` and `at_s`, without the arrays they were measured from."""

    __slots__ = ("at_s", "_body")

    def __init__(self, body: dict):
        self._body = body
        self.at_s = float(body["atS"])

    def as_json(self) -> dict:
        return self._body


def _read_exact(fd: int, count: int) -> bytes:
    """`count` bytes from a pipe, waited for; ChildGone at its end."""
    chunks = []
    remaining = count
    while remaining:
        chunk = os.read(fd, remaining)
        if not chunk:
            raise ChildGone("the pipe closed")
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _write_all(fd: int, parts: list) -> None:
    """Every byte of `parts` down a pipe, in as few writes as it takes
    (one, while the reader keeps reading)."""
    views = [memoryview(part).cast("B") for part in parts if len(part)]
    while views:
        written = os.writev(fd, views)
        while written and views:
            if written >= len(views[0]):
                written -= len(views[0])
                views.pop(0)
            else:
                views[0] = views[0][written:]
                written = 0


def _widen(fd: int) -> None:
    try:
        import fcntl
        fcntl.fcntl(fd, F_SETPIPE_SZ, PIPE_BYTES)
    except (ImportError, OSError, ValueError):
        pass  # not Linux, or not allowed: the reader takes more turns instead


def _request(header: dict, planes: list) -> list:
    """A request's parts: its frame, its header, its planes."""
    body = json.dumps(header, separators=(",", ":")).encode()
    if not planes:
        return [REQUEST.pack(REQUEST_MAGIC, len(body), 0, 0, 0), body]
    rows, columns = planes[0].shape
    return [REQUEST.pack(REQUEST_MAGIC, len(body), rows, columns, len(planes)),
            body, *(plane.data for plane in planes)]


def _reply(fd: int, deadline: float | None = None) -> dict:
    """One reply, read as it arrives (whole, as a rule). With a deadline
    (a monotonic time) the wait for it is bounded here; without one it is
    whoever watches the child's to end."""
    data = b""
    while True:
        if len(data) >= REPLY.size:
            magic, length = REPLY.unpack_from(data)
            if magic != REPLY_MAGIC or len(data) > REPLY.size + length:
                raise ChildGone("not a reply")
            if len(data) == REPLY.size + length:
                return json.loads(data[REPLY.size:])
        if deadline is not None:
            wait = deadline - time.monotonic()
            if wait <= 0 or not select.select([fd], [], [], wait)[0]:
                raise ChildGone("no answer in time")
        chunk = os.read(fd, 1 << 17)
        if not chunk:
            raise ChildGone("the pipe closed")
        data += chunk


def wire_row(row: dict) -> dict:
    """The pose row as it crosses the pipe: its frame, its time and the
    four keypoints of the pelvis frame."""
    keypoints = row.get("keypoints") or {}
    return {
        "frame": row["frame"], "atS": row["atS"],
        "keypoints": ({name: keypoints[name] for name in FRAME_KEYPOINTS
                       if name in keypoints} or None),
    }


class DescriptorProcess:
    """`DescriptorWorker.step`, measured in a child process."""

    def __init__(self, telemetry=None, python: str | None = None,
                 command: list[str] | None = None,
                 step_timeout_s: float = STEP_TIMEOUT_S,
                 start_timeout_s: float = START_TIMEOUT_S):
        self.telemetry = telemetry
        self.command = command or [python or sys.executable, "-u",
                                   str(Path(__file__).resolve()), "--serve"]
        self.step_timeout_s = step_timeout_s
        self.start_timeout_s = start_timeout_s
        # Children replaced after the first, and steps measured in the
        # calling thread for want of one.
        self.restarts = 0
        self.local_steps = 0
        # The child's own time for the last frame it measured.
        self.compute_ms: float | None = None
        self._lock = threading.Lock()
        self._proc: subprocess.Popen | None = None
        self._failures = 0
        # The in-thread worker, once no child can be had.
        self._local: DescriptorWorker | None = None
        # The child a request is out to and when it is given up on, for
        # the watch (below); None between requests.
        self._out: tuple[subprocess.Popen, float] | None = None
        self._closed = threading.Event()
        self._watch: threading.Thread | None = None
        with self._lock:
            self._start()

    # -- the child's life ----------------------------------------------------

    @property
    def in_process(self) -> bool:
        """Whether the arithmetic has gone back to the calling thread."""
        return self._local is not None

    @property
    def pid(self) -> int | None:
        return self._proc.pid if self._proc is not None else None

    def _count(self, name: str, by: int = 1) -> None:
        if self.telemetry is not None and by:
            self.telemetry.count(name, by)

    def _start(self) -> None:
        """A child, up and answering; or the in-thread worker."""
        self._stop()
        proc = None
        try:
            proc = subprocess.Popen(self.command, stdin=subprocess.PIPE,
                                    stdout=subprocess.PIPE, bufsize=0)
            _widen(proc.stdin.fileno())
            hello = _reply(proc.stdout.fileno(),
                           time.monotonic() + self.start_timeout_s)
            if not hello.get("ready"):
                raise ChildGone("the child did not say it was ready")
        except (OSError, ValueError, struct.error, ChildGone) as error:
            print(f"descriptor process: could not start ({error!r}); "
                  f"measuring in the producer's own thread", flush=True)
            self._proc = proc
            self._stop()
            self._fall_back()
            return
        self._proc = proc
        if self._watch is None:
            self._watch = threading.Thread(target=self._watch_loop,
                                           name="descriptor-watch", daemon=True)
            self._watch.start()

    def _stop(self) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        for pipe in (proc.stdin, proc.stdout):
            try:
                if pipe is not None:
                    pipe.close()
            except OSError:
                pass
        try:
            proc.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)

    def _watch_loop(self) -> None:
        """A request waits on the child without the interpreter, in one
        write and one read, so nothing in that thread can time it. This
        one does: a child with a request out past its time is killed,
        which ends the write or the read with the pipe's end."""
        while not self._closed.wait(min(0.25, self.step_timeout_s / 4)):
            out = self._out
            if out is not None and time.monotonic() > out[1]:
                try:
                    out[0].kill()
                except OSError:
                    pass

    def _fall_back(self) -> None:
        if self._local is None:
            self._local = DescriptorWorker()
            self._count("descriptorProcessFallbacks")

    def _replace(self, error: Exception) -> None:
        """The child is gone: another in its place, unless they keep going."""
        self._failures += 1
        self.restarts += 1
        self._count("descriptorProcessRestarts")
        print(f"descriptor process: {error} (restart {self.restarts})",
              flush=True)
        if self._failures > MAX_RESTARTS_IN_A_ROW:
            print("descriptor process: not staying up; measuring in the "
                  "producer's own thread", flush=True)
            self._stop()
            self._fall_back()
            return
        self._start()

    def _ask(self, header: dict, planes: list) -> dict:
        proc = self._proc
        if proc is None:
            raise ChildGone("no child")
        self._out = (proc, time.monotonic() + self.step_timeout_s)
        try:
            _write_all(proc.stdin.fileno(), _request(header, planes))
            body = _reply(proc.stdout.fileno())
        except (OSError, ValueError, struct.error) as error:
            raise ChildGone(repr(error)) from error
        finally:
            self._out = None
        self._failures = 0
        return body

    # -- the worker's contract -------------------------------------------------

    def reset(self) -> None:
        """A new stream: the child's worker starts over."""
        with self._lock:
            if self._local is not None:
                self._local.reset()
                return
            try:
                self._ask({"reset": True}, [])
            except ChildGone as error:
                self._replace(error)  # a new child starts fresh

    def step(self, row: dict, image: np.ndarray | None):
        """`DescriptorWorker.step`: the 30 fps sample and, on the 6 fps
        grid, the 6 fps one, each None while its pair is not consecutive."""
        return self.steps([(row, image)])[0]

    def steps(self, frames: list) -> list:
        """`step` for each `(row, image)` of `frames`, in order: one write
        and one reply for as many as a batch holds."""
        prepared = []
        for row, image in frames:
            row = wire_row(row)
            # A row the pelvis frame cannot be built from is measured on no
            # pixels (`DescriptorWorker` breaks the pair on it): none are sent.
            if image is not None and frame_of(row) is None:
                image = None
            prepared.append((row, None if image is None
                             else np.ascontiguousarray(image, dtype=np.uint8)))
        out: list = []
        with self._lock:
            for batch in self._batches(prepared):
                out.extend(self._measure(batch))
        return out

    @staticmethod
    def _batches(prepared: list):
        """The frames in order, cut where a batch is full or the planes
        change shape (they do not, within a stream)."""
        batch: list = []
        shape, size = None, 0
        for row, plane in prepared:
            if plane is not None:
                full = size > 0 and size + plane.nbytes > MAX_BATCH_BYTES
                if batch and (full or (shape is not None and plane.shape != shape)):
                    yield batch
                    batch, shape, size = [], None, 0
                shape = plane.shape
                size += plane.nbytes
            batch.append((row, plane))
            if len(batch) >= MAX_BATCH:
                yield batch
                batch, shape, size = [], None, 0
        if batch:
            yield batch

    def _measure(self, batch: list) -> list:
        header = {"rows": [row for row, _ in batch],
                  "pixels": [plane is not None for _, plane in batch]}
        planes = [plane for _, plane in batch if plane is not None]
        for _ in range(2):
            if self._local is not None:
                self.local_steps += len(batch)
                self._count("descriptorsInThread", len(batch))
                return [self._local.step(row, plane) for row, plane in batch]
            try:
                body = self._ask(header, planes)
                results = body["results"]
                if len(results) != len(batch):
                    raise ChildGone("not this batch's reply")
            except (ChildGone, KeyError, TypeError) as error:
                self._replace(error)
                continue
            for compute in body.get("computeMs") or []:
                self.compute_ms = compute
                if self.telemetry is not None:
                    self.telemetry.observe("descriptorsCompute", compute / 1000.0)
            return [(WireSample(fast) if fast is not None else None,
                     WireSample(slow) if slow is not None else None)
                    for fast, slow in results]
        # Two children in a row failed on these frames: they go
        # unmeasured, and the pair after them starts over.
        self._count("descriptorErrors", len(batch))
        return [(None, None)] * len(batch)

    def close(self) -> None:
        self._closed.set()
        with self._lock:
            self._stop()
            if self._local is not None:
                self._local.close()


# -- the child -------------------------------------------------------------------


def serve(in_fd: int = 0, replies: int | None = None) -> int:
    """Answer requests until the input pipe closes. `replies` is the pipe
    the answers go down; without one it is this process's standard output,
    taken as `_take_standard_output` does."""
    if replies is None:
        replies = _take_standard_output()
    worker = DescriptorWorker()

    def reply(body: dict) -> None:
        data = json.dumps(body, separators=(",", ":")).encode()
        _write_all(replies, [REPLY.pack(REPLY_MAGIC, len(data)), data])

    try:
        reply({"ready": True, "pid": os.getpid()})
        while True:
            try:
                answer = _answer(worker, in_fd)
            except ChildGone:
                return 0  # the producer closed the pipe: it is done, or gone
            if answer is None:
                print("descriptor process: not a request; stopping",
                      file=sys.stderr, flush=True)
                return 1
            reply(answer)
    except BrokenPipeError:
        return 0  # nobody reads the replies: the producer let this child go


def _answer(worker: DescriptorWorker, in_fd: int) -> dict | None:
    """One request read and measured: its reply, or None for bytes that
    are not a request. The request's planes are this call's alone, so the
    frames are let go when it returns and the child waits for the next
    request holding none."""
    magic, length, rows, columns, count = REQUEST.unpack(
        _read_exact(in_fd, REQUEST.size))
    if magic != REQUEST_MAGIC:
        return None
    header = json.loads(_read_exact(in_fd, length))
    # The whole request is read before anything is measured or written:
    # the producer is in its one write until then.
    planes = [np.frombuffer(_read_exact(in_fd, rows * columns),
                            dtype=np.uint8).reshape(rows, columns)
              for _ in range(count)]
    if header.get("reset"):
        worker.reset()
        return {"reset": True}
    results, compute = [], []
    waiting = iter(planes)
    for row, pixels in zip(header["rows"], header["pixels"]):
        started = time.perf_counter()
        fast, slow = worker.step(row, next(waiting) if pixels else None)
        compute.append(round((time.perf_counter() - started) * 1000.0, 3))
        results.append([fast.as_json() if fast is not None else None,
                        slow.as_json() if slow is not None else None])
    return {"results": results, "computeMs": compute}


if __name__ == "__main__":
    if _REPLIES_FD is None:
        print(__doc__)
        sys.exit(2)
    sys.exit(serve(replies=_REPLIES_FD))
