"""The producer: a media stream in, keypoints, descriptors and labels out.

This process is the only one in the enclave that holds an audio sample,
and with one child of its own the only one that holds a decoded frame: the
regional motion descriptors are measured in a process the producer starts
for that alone (workload/pixel/descriptor_process.py), which is handed
each frame's luma over a pipe and hands back numbers. One ffmpeg decode at
30fps yuv420p feeds everything visual: the Y plane is what the regional
motion descriptors are measured on, and the frames on the pose cadence (--pose-fps, 9 by default: the grid
slot nearest each ninth of a second, CadencePicker) are converted to RGB
for the pose worker (RT-DETRv4 person detection, then Sapiens2-1B
keypoints). Pose runs in its own thread behind a bounded queue; a stalled
or slow pose drops frames - counted, clock still advanced with
keypoint-less rows, released to the assembler in slot order - rather than
ever blocking the decode. Rows come out of the online interpolator at
frame cadence, the descriptors out of the pair arithmetic at both cadences
(workload/pixel/motion.py), and both are handed over a local socket to the
analysis process (analysis/protocol.md), whose readings come back to be
posted to the trainer. With --audio a second ffmpeg reads the same
stream's audio track as 16 kHz mono PCM for the audio stage
(workload/audio/audio_stage.py), which classifies it into non-speech
vocalization labels with level, pitch and each second's spectral shape and
sends those numbers over the same socket; with --beats as well a second
AudioSet tagger's class scores and window embedding over each of its
trailing windows, once a second (workload/audio/beats.py). Frames go
no further than this file, the descriptor process and the overlay
renderer, which draws the view returned to the same user's phone (the
picture, with the keypoints when the phone asks); samples go no further
than the audio stage.

Two run shapes, one binary:

  local / testbed   --stream <url> [--duration N]: produce immediately,
                    capture JSONL to --sink-dir, exit at EOF or duration.
  serve             --serve: wait for GET /produce?stream=...&duration=...,
                    hold the response open as SSE for the session and stop
                    when the client closes or says POST /stop. `stream`
                    may be a file under the models mount (played at -re
                    pace, ending at EOF) and `run=<name>` uploads the
                    session's capture, raw pose rows included, to
                    gs://<capture-bucket>/runs/<name>/ when it ends - never
                    in --tee mode, where no capture leaves the enclave.

    python producer.py --stream rtsps://localhost:8322/cam \
        --pose sideload --track /path/to/capture --duration 150 \
        --analysis-socket /run/analysis.sock

(`--track` names a captured session - the directory holding its
`poses.jsonl` - which `--pose sideload` replays in place of the GPU. With
no `--analysis-socket` the pixel path runs alone and nothing is posted.)
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import re
import signal
import struct
import subprocess
import sys
import threading
import uuid
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "audio"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pixel"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis_link import open_link  # noqa: E402
from descriptor_process import MAX_BATCH as DESCRIPTORS_BATCH  # noqa: E402
from descriptor_process import DescriptorProcess  # noqa: E402
from audio_stage import TAGGER_WINDOWS_S, AudioSource, AudioStage  # noqa: E402
from cadence import CadencePicker, FreshPicker  # noqa: E402
from camlink_gateway import (CamlinkGateway, GatewayError,  # noqa: E402
                             parse_expectation)
from egress import Egress, EgressError  # noqa: E402
from external_source import FACE_EXTERNAL_PATH, ExternalSource, SourceError  # noqa: E402
from hud_card import HudCard  # noqa: E402
from share import Share, ShareError  # noqa: E402
from live_pose import GpuPose, SideloadPose, prefetch_model_store  # noqa: E402
from motion import FRAMES_PER_POSE, RowAssembler  # noqa: E402
from overlay import (DEFAULT_OVERLAY, OVERLAYS, build_renderer,  # noqa: E402
                     parse_overlay, parse_renditions)
from record import DEFAULT_PART_S, Record, RecordKeeper  # noqa: E402
from relay_proxy import (RelayProxy, location_secret,  # noqa: E402
                         route as relay_route)
from sinks import Capture, Poster  # noqa: E402
from sync import ViewSync  # noqa: E402
from tee_mode import (CLIENT_NONCE, SEAL_HEADER, IdleExit, SealError,  # noqa: E402
                      TeeMode, bearer as bearer_token, cors_headers)
from telemetry import Telemetry  # noqa: E402

FPS = 30.0
# The geometry a live stream is decoded at: the probed aspect with its long
# edge here. The phones ask for 1280x720 (web/src/camera/useCamera.ts), so
# a phone that has finished ramping decodes at its own size; one still
# ramping (or throttled) is upscaled to it rather than pinning the session
# at whatever the first seconds carried.
STREAM_LONG_SIDE = 1280
POSE_QUEUE_DEPTH = 2
# The probe cadence while a path has no video track: an ffprobe against
# the loopback relay. The secondary view (Decoder.wait_for_track) waits as
# long as the session lasts; the primary waits TRACK_ABSENT_MAX_S - the
# relay's re-pull of a fixed camera after its tunnel dropped and came back,
# or the connector's capture starting, is a matter of seconds, and a
# session that gave up at the first probe cost a whole /produce attempt
# (2026-09-11: "no video track on ext" on the second attempt of every
# switch to the connector's camera).
TRACK_RETRY_S = 3.0
TRACK_ABSENT_MAX_S = 15.0
# A video track that is announced but carries no frame yet - the connector
# drops video while its tunnel catches up and resumes at the next keyframe,
# within seconds - is probed again this often, and given up on as a track
# without frames after STARVED_TRACK_MAX_S in that state (the primary; the
# secondary waits as it waits for a track).
STARVED_RETRY_S = 1.0
STARVED_TRACK_MAX_S = 30.0
# The pose cadence, both views: --pose-fps, and --face-pose-fps for the
# phone's view when it differs (tee/entrypoint.sh sets the body's; the face
# follows it unless told otherwise). Which grid frames a cadence takes is
# cadence.CadencePicker's: 9 fps is slots 0, 3, 7, 10, ... of the 30 fps
# grid.
DEFAULT_POSE_FPS = 9.0
# stream-reader (workload/reader): reads a live stream's video track with
# the time its sender gave each frame and hands the frames over as records
# (workload/reader/record). Without the binary a live stream is decoded
# by ffmpeg as before, timed by arrival.
STREAM_READER_BIN = os.environ.get("STREAM_READER_BIN", "/app/bin/stream-reader")
# The record header, little-endian: magic, version, flags, codec,
# reserved, seq, ntp_ns, rtp_ts, width, height, length; then the reader's
# running counts for the connection - RTP packets lost, packets it could
# not read, units it left out (damaged, or the decoder behind), units the
# decoder gave no frame for - and the units queued for and inside the
# decoder as the frame was written; four reserved bytes.
RECORD = struct.Struct("<4sBBBBIqIHHIIIIIHH4x")
RECORD_MAGIC = b"MSFR"
RECORD_VERSION = 2
# The running counts' telemetry counters, in header order, and the depths'
# gauges; a second view's carry its name in front (`faceReaderPacketsLost`).
READER_COUNTERS = ("readerPacketsLost", "readerErrors", "readerUnitsDropped",
                   "readerUnitsSkipped")
READER_GAUGES = ("readerQueued", "readerPending")
RECORD_NTP_VALID = 0x01
RECORD_KEYFRAME = 0x02
RTP_CLOCK = 90000
# The 30 fps grid a live view's frames are laid on by their time. A gap up
# to this is filled by repeating the last frame (a sender below 30 fps, a
# frame the relay dropped); a longer one - a reconnect, a pause - is left
# as a jump in the frame index, the way the stream really went.
GRID_DUP_MAX_S = 0.5
# A sender whose clock is further than this from the enclave's is not
# believed: its view is timed by arrival instead, and says so.
CLOCK_SKEW_MAX_S = 10.0
# A run name becomes a capture sub-directory and a GCS path segment.
RUN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
# The only files a /produce request may name: the bucket mount. A track or
# clip path from the query is normalised and must sit under this root; the
# CLI's own defaults are the operator's and are not checked.
MOUNT_ROOT = os.environ.get("POSE_MOUNT_ROOT", "/models")


def mounted_path(candidate: str) -> str | None:
    """`candidate` as a normalised path under MOUNT_ROOT, or None."""
    normalized = os.path.normpath(candidate)
    root = os.path.normpath(MOUNT_ROOT) + os.sep
    if normalized.startswith(root):
        return normalized
    return None


PENDING_CAP = 256
# Decided frames waiting for the descriptors thread; ~8 MB of 4K luma each.
# A little over a second of them. The queue is there for the bunches the
# decisions arrive in (each pose row released frees the frames under it),
# not to bank a backlog: a frame leaves a full queue a queue's length
# late, and every row behind it as late again, so a stage that cannot
# keep up is better short of frames than behind the stream. At 128 a full
# queue was four seconds of the session.
DESCRIPTORS_QUEUE_DEPTH = 36
# The last slots of that queue are kept for frames on the 6 fps grid
# (every FRAMES_PER_POSE-th frame, motion.py): the slow descriptor needs
# both frames of its pair, so a dropped grid frame costs two slow rows,
# and the analysis's state path is laid out on that grid. Under load the
# 30 fps path thins first; the 6 fps series stays whole until the queue
# is full outright. 2026-09-16 half of all frames' descriptors were
# dropped and the 6 fps series arrived at a fifth of its density. Six
# slots: a second of the grid.
DESCRIPTORS_GRID_RESERVE = 6


def descriptors_admit(frame: int, queued: int,
                      depth: int = DESCRIPTORS_QUEUE_DEPTH,
                      reserve: int = DESCRIPTORS_GRID_RESERVE) -> bool:
    """Whether a decided frame may join the descriptors queue: a frame on
    the 6 fps grid while there is any room, any other while the reserve
    is untouched. `queued` is the queue's depth now."""
    if frame % FRAMES_PER_POSE == 0:
        return queued < depth
    return queued < depth - reserve
STALL_RESTART_S = 10.0
# A video track that is announced but carries no frame yet - the connector
# drops video while its tunnel catches up and resumes at the next keyframe,
# within seconds - is probed again this often, and given up on as a track
# without frames after STARVED_TRACK_MAX_S in that state.
STARVED_RETRY_S = 1.0
STARVED_TRACK_MAX_S = 30.0
LOG_EVERY_S = 15.0
# Summary keys the producer owns; the analysis summary never overwrites them.
RESERVED_SUMMARY_KEYS = frozenset({
    "bootMs", "counters", "gauges", "stagesMs", "run", "captureDir",
    "overlay",
})


def pipe_size(probed: tuple[int, int],
              long_side: int = STREAM_LONG_SIDE) -> tuple[int, int]:
    """The fixed geometry a live stream is decoded at.

    The probed aspect with its long edge at `long_side`, both sides even
    (yuv420p), never smaller than what was probed: a 360x640 ramp-up frame
    becomes 720x1280, a 1080x1920 phone stays 1080x1920.
    """
    width, height = probed
    if width <= 0 or height <= 0:
        raise ValueError(f"probe without a geometry: {width}x{height}")
    scale = max(1.0, long_side / max(width, height))

    def even(value: float) -> int:
        return max(2, int(round(value * scale / 2)) * 2)

    return even(width), even(height)


class StarvedTrack(RuntimeError):
    """A video track the relay announces but no frame of which reached the
    probe: the sender is between keyframes with its video gated, or has
    not started sending it yet."""


class Decoder:
    """ffmpeg rawvideo yuv420p frames off a stream, with reconnect.

    A live stream's geometry is pinned: the probe decides the aspect, the
    pipe carries `pipe_size` of it, and ffmpeg scales (letterboxing if the
    aspect turns) so every read is exactly one frame. Without the pin the
    reader trusted `ffprobe`'s size while the phone's encoder was still
    ramping up: the iPad of 2026-09-08 was probed at half its final
    resolution, ffmpeg's raw output followed its own first frame, and every
    720x1280 frame was sliced into four 360x640 "frames" - stripes and false
    colour on the overlay, 120 frames/s in the telemetry, the pose fed
    garbage. Files keep their native size; nothing changes theirs.

    `stopping` is honoured between reconnects as well as between frames: a
    session whose camera has left the relay sits in the reconnect loop, and
    a `/stop` that only the frame loop checked never landed there - the
    orphaned slot kept its GPU until the duration cap (2026-09-04, phone
    closed while the trainer was replaced). `lost_after_s` bounds that loop
    on its own: with no frames for that long the stream is treated as
    ended, the way a file ending is, and the session writes its summary.
    0 keeps reconnecting forever, the standing behaviour for a persistent
    RTSP source.

    A track that is there but starved - announced, no frame of it within
    ffprobe's window, which is the connector dropping video while its
    tunnel catches up - is waited for, for at most `STARVED_TRACK_MAX_S`:
    the connector resumes at its next keyframe, and a probe of 0x0 is not a
    geometry to pin the pipe to.

    `wait_for_track` is the secondary view's shape (the phone's camera
    beside a fixed one): a path with no video track yet - the phone has
    not published, or is between cameras - is not an error but a wait,
    probed again every `TRACK_RETRY_S` until a track is there or the
    session stops. The primary waits the same way for at most
    `TRACK_ABSENT_MAX_S` (the relay pulling a fixed camera again after its
    tunnel came back, the connector's capture starting) and then raises:
    its track is what the session was started for. A track that is there but starved - announced,
    no frame of it within ffprobe's window, which is the connector dropping
    video while its tunnel catches up - is waited for by both, the primary
    for at most `STARVED_TRACK_MAX_S`: the connector resumes at its next
    keyframe, and a probe of 0x0 is not a geometry to pin the pipe to.

    Time. A live stream is read through stream-reader when the binary is
    there (`reader_bin`, STREAM_READER_BIN): each frame comes with the
    moment its sender gave it (the RTCP sender report's NTP time), and the
    frames are laid on the 30 fps grid by that moment - slot zero is the
    first frame's, the view's `epoch`, and a frame's index is how many
    slots its time is past it. A sender below 30 fps repeats the last
    frame into the slots it skips (`frameDup`); a frame timed at or before
    the last slot filled is dropped (`frameEarly`); a gap longer than
    GRID_DUP_MAX_S is left as a jump (`frameGap`), and the epoch survives
    reconnects, so the index says where in the stream a frame really is.
    `timing` says how the view is timed: `ntp` on the sender's clock, or
    `arrival` - the reader is absent, the sender does not report, or its
    clock is more than CLOCK_SKEW_MAX_S from this host's (`clockSkew`) -
    in which case the grid runs on the frames' RTP timestamps from an
    arrival-time epoch, or, without the reader, on the ffmpeg cadence as
    before. Two views on `ntp` line up exactly (sync.py); a `file` keeps
    its own count.

    Loss. The reader leaves out a unit that arrived damaged, or that came
    while its decoder was behind, with every unit after it up to the next
    whole keyframe, and each record says what it has lost and left out on
    the connection so far. Those become this view's counters
    (READER_COUNTERS) and the depths its gauges (READER_GAUGES), named for
    the view: `view` is "" for the body, or the second view's name
    ("face", "faceView"), which goes in front.
    """

    def __init__(self, url: str, telemetry: Telemetry,
                 realtime: bool = False,
                 stopping: threading.Event | None = None,
                 lost_after_s: float = 0.0, clock=time.monotonic,
                 sleep=time.sleep, wait_for_track: bool = False,
                 reader_bin: str | None = None, wall=time.time,
                 view: str = ""):
        self.url = url
        self.view = view
        self.telemetry = telemetry
        self.stopping = stopping
        self.lost_after_s = float(lost_after_s or 0.0)
        self.clock = clock
        self.sleep = sleep
        self.wall = wall
        self.wait_for_track = wait_for_track
        # A file decodes as fast as ffmpeg can read it, which starves a
        # real GPU pose worker of wall time and craters the delivered pose
        # cadence in media time. -re paces a file like the camera it stands
        # in for; network streams pace themselves.
        network = url.startswith(("rtsp://", "rtsps://"))
        self.network = network
        self.realtime = realtime and not network
        # Whether something outside this process sets the frame cadence -
        # the camera, or -re standing in for it. An unpaced file is the
        # offline sideload, and there the decoder waits for the descriptors
        # rather than dropping them.
        self.paced = realtime or network
        self.proc: subprocess.Popen | None = None
        # What the pipe carries. A live stream's is `pipe_size` of the probe
        # and ffmpeg is told to deliver exactly it; a file's is its own.
        self.size: tuple[int, int] | None = None
        self.probed: tuple[int, int] | None = None
        # The reader, when a live stream has one to be read through.
        self.reader_bin = (STREAM_READER_BIN if reader_bin is None
                           else reader_bin)
        self.use_reader = network and bool(self.reader_bin) and os.path.isfile(
            self.reader_bin)
        # How the frames are timed (see the class docstring) and slot
        # zero's moment: the sender's clock as unix seconds on `ntp`, this
        # host's on `arrival`; None for a file, or before the first frame.
        self.timing = ("file" if not network
                       else "ntp" if self.use_reader else "arrival")
        self.epoch: float | None = None
        self._said_skew = False

    def _probe(self) -> tuple[int, int]:
        out = subprocess.run(
            ["ffprobe", "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "json",
             *self._input_flags(), self.url],
            capture_output=True, text=True, timeout=30,
        )
        streams = json.loads(out.stdout or "{}").get("streams") or []
        if not streams:
            # The relay finalised the path without a video track: the
            # publisher's video packets came after its gather timeout, or
            # it never sent any. Nothing to decode; said plainly.
            raise RuntimeError(f"no video track on {self.url}")
        stream = streams[0]
        width = int(stream.get("width") or 0)
        height = int(stream.get("height") or 0)
        if width <= 0 or height <= 0:
            # The track is there (the relay's description names the codec)
            # but ffprobe saw no frame of it within its analysis window:
            # the connector is dropping video while its tunnel catches up.
            # No geometry to pin the pipe to yet; waited for, not divided
            # by (2026-09-10: every run of a session ended on a
            # ZeroDivisionError in pipe_size while the gate was shut).
            raise StarvedTrack(f"video track on {self.url} carries no frames yet")
        return width, height

    def _input_flags(self) -> list[str]:
        if self.url.startswith(("rtsp://", "rtsps://")):
            return ["-rtsp_transport", "tcp"]
        return []

    def _filters(self) -> str:
        """The -vf chain: the cadence, and for a live stream the geometry.

        `scale` keeps the aspect and never exceeds the pipe size, `pad`
        centres the result in it, so a sender that changes resolution (or
        turns) still delivers frames of exactly `self.size` down the pipe.
        """
        chain = f"fps={FPS:g}"
        if self.network:
            width, height = self.size
            chain += (f",scale={width}:{height}:force_original_aspect_ratio="
                      f"decrease:force_divisible_by=2,"
                      f"pad={width}:{height}:-1:-1")
        return chain

    def _argv(self) -> list[str]:
        pacing = ["-re"] if self.realtime else []
        return ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                *pacing, *self._input_flags(), "-i", self.url,
                "-vf", self._filters(), "-f", "rawvideo",
                "-pix_fmt", "yuv420p", "pipe:1"]

    def _reader_argv(self) -> list[str]:
        width, height = self.size
        return [self.reader_bin, "-url", self.url,
                "-width", str(width), "-height", str(height)]

    def _spawn(self) -> None:
        argv = self._reader_argv() if self.use_reader else self._argv()
        self.proc = subprocess.Popen(argv, stdout=subprocess.PIPE)

    def _stopped(self) -> bool:
        return self.stopping is not None and self.stopping.is_set()

    def _await_probe(self) -> tuple[int, int] | None:
        """The probe, repeated while the track is not yet decodable.

        A track that is starved (`StarvedTrack`: announced, no frame of it
        within ffprobe's window - the connector dropping video while its
        tunnel catches up) is probed again every STARVED_RETRY_S, for at
        most STARVED_TRACK_MAX_S, then raised as an error. A track that is
        not there at all is probed again every TRACK_RETRY_S: for at most
        TRACK_ABSENT_MAX_S, then raised, unless `wait_for_track`, in which
        case both shapes are waited for as long as the session lasts. None
        once the session stopped while waiting.
        """
        starved_since: float | None = None
        absent_since: float | None = None
        while True:
            if self._stopped():
                return None
            try:
                return self._probe()
            except StarvedTrack as error:
                now = self.clock()
                if starved_since is None:
                    starved_since = now
                    print(f"decoder: {self.url} has a video track but no "
                          f"frames yet; waiting for its next keyframe",
                          flush=True)
                elif (now - starved_since >= STARVED_TRACK_MAX_S
                      and not self.wait_for_track):
                    raise RuntimeError(
                        f"{error} after {STARVED_TRACK_MAX_S:g} s") from None
                self.telemetry.count("starvedProbes")
                retry_s = STARVED_RETRY_S
            except (RuntimeError, OSError, ValueError,
                    subprocess.TimeoutExpired) as error:
                now = self.clock()
                if absent_since is None:
                    absent_since = now
                    print(f"decoder: {self.url} has no video track yet "
                          f"({error}); waiting", flush=True)
                elif (now - absent_since >= TRACK_ABSENT_MAX_S
                      and not self.wait_for_track):
                    raise RuntimeError(
                        f"{error} after {TRACK_ABSENT_MAX_S:g} s") from None
                self.telemetry.count("trackWaits")
                retry_s = TRACK_RETRY_S
            deadline = self.clock() + retry_s
            while self.clock() < deadline:
                if self._stopped():
                    return None
                self.sleep(min(0.25, max(0.0, deadline - self.clock())))

    def frames(self):
        """Yields (index, at_s, yuv) forever; index survives reconnects."""
        if self.size is None:
            probed = self._await_probe()
            if probed is None:
                return
            self.probed = probed
            self.size = pipe_size(self.probed) if self.network else self.probed
            print(f"decoder: {self.url} probed {self.probed[0]}x{self.probed[1]}, "
                  f"decoding at {self.size[0]}x{self.size[1]}"
                  + (" through stream-reader" if self.use_reader else ""),
                  flush=True)
        if self.use_reader:
            yield from self._frames_from_reader()
        else:
            yield from self._frames_from_ffmpeg()

    def _ended(self, lost_since: float | None) -> tuple[bool, float | None]:
        """The pipe ended: whether to give up, and the loss clock.
        Reconnects a network stream after a second; a file is over."""
        self.telemetry.count("reconnects")
        self.proc.stdout.close()
        self.proc.wait()
        self.proc = None
        if not self.url.startswith(("rtsp://", "rtsps://")):
            return True, lost_since  # a file ended; only network streams reconnect
        now = self.clock()
        if lost_since is None:
            lost_since = now
        elif self.lost_after_s and now - lost_since >= self.lost_after_s:
            self.telemetry.count("inputLost")
            print(f"decoder: no frames from {self.url} for "
                  f"{now - lost_since:.0f}s; treating the stream as "
                  "ended", flush=True)
            return True, lost_since
        self.sleep(1.0)
        return False, lost_since

    def _frames_from_ffmpeg(self):
        """ffmpeg's rawvideo pipe: one frame per read, timed by count."""
        width, height = self.size
        frame_bytes = width * height * 3 // 2
        index = 0
        lost_since: float | None = None
        while True:
            if self._stopped():
                return
            if self.proc is None or self.proc.poll() is not None:
                self._spawn()
            buffer = self.proc.stdout.read(frame_bytes)
            if len(buffer) < frame_bytes:
                ended, lost_since = self._ended(lost_since)
                if ended:
                    return
                continue
            lost_since = None
            if self.epoch is None:
                self.epoch = self.wall()
            yuv = np.frombuffer(buffer, np.uint8).reshape(
                height * 3 // 2, width)
            yield index, index / FPS, yuv
            index += 1

    def _read_exact(self, n: int) -> bytes:
        """Up to n bytes from the reader's pipe; short at its end."""
        out = self.proc.stdout.read(n)
        while len(out) < n:
            more = self.proc.stdout.read(n - len(out))
            if not more:
                break
            out += more
        return out

    def _view_metric(self, name: str) -> str:
        """`name` as this view's: the body's as it is, a second view's with
        the view's name in front (`readerQueued`, `faceReaderQueued`)."""
        if not self.view:
            return name
        return self.view + name[0].upper() + name[1:]

    def _frames_from_reader(self):
        """stream-reader's records, laid on the grid by their time."""
        width, height = self.size
        frame_bytes = width * height * 3 // 2
        next_index = 0          # the next slot to fill
        last_yuv: np.ndarray | None = None
        lost_since: float | None = None
        # This connection's RTP timeline, for `arrival` timing: the first
        # frame's timestamp, its unwrapped position, and its wall moment.
        rtp_first: int | None = None
        rtp_prev: int | None = None
        rtp_pos = 0
        conn_wall: float | None = None
        conn_timing: str | None = None
        # This connection's running counts as last reported (a new reader
        # starts them over).
        counted = (0,) * len(READER_COUNTERS)
        while True:
            if self._stopped():
                return
            if self.proc is None or self.proc.poll() is not None:
                self._spawn()
                rtp_first = rtp_prev = None
                rtp_pos = 0
                conn_wall = conn_timing = None
                counted = (0,) * len(READER_COUNTERS)
            header = self._read_exact(RECORD.size)
            if len(header) < RECORD.size:
                ended, lost_since = self._ended(lost_since)
                if ended:
                    return
                continue
            (magic, version, flags, _codec, _pad, _seq, ntp_ns, rtp_ts,
             rec_width, rec_height, length, *counts) = RECORD.unpack(header)
            if (magic != RECORD_MAGIC or version != RECORD_VERSION
                    or (rec_width, rec_height) != (width, height)
                    or length != frame_bytes):
                # Not a record of ours, or not the frame we asked for: the
                # pipe is out of step; start it over.
                self.telemetry.count("readerDesync")
                print(f"decoder: {self.url} reader out of step "
                      f"(magic {magic!r} v{version} {rec_width}x{rec_height} "
                      f"{length} bytes); restarting it", flush=True)
                self.proc.kill()
                ended, lost_since = self._ended(lost_since)
                if ended:
                    return
                continue
            buffer = self._read_exact(length)
            if len(buffer) < length:
                ended, lost_since = self._ended(lost_since)
                if ended:
                    return
                continue
            lost_since = None
            totals = tuple(counts[:len(READER_COUNTERS)])
            for name, total, before in zip(READER_COUNTERS, totals, counted):
                if total > before:
                    self.telemetry.count(self._view_metric(name), total - before)
            counted = totals
            for name, depth in zip(READER_GAUGES, counts[len(READER_COUNTERS):]):
                self.telemetry.gauge(self._view_metric(name), depth)
            now = self.wall()
            # This connection's timing, decided on its first frame.
            if conn_timing is None:
                conn_timing = "ntp" if flags & RECORD_NTP_VALID else "arrival"
                if conn_timing == "ntp":
                    skew = ntp_ns / 1e9 - now
                    if abs(skew) > CLOCK_SKEW_MAX_S:
                        self.telemetry.count("clockSkew")
                        if not self._said_skew:
                            self._said_skew = True
                            print(f"decoder: {self.url} sender clock is "
                                  f"{skew:+.1f}s from this host's; timing "
                                  "the view by arrival", flush=True)
                        conn_timing = "arrival"
                if conn_timing == "arrival" and self.timing != "arrival":
                    self.telemetry.count("arrivalTimed")
                self.timing = conn_timing
                conn_wall = now
                rtp_first = rtp_prev = rtp_ts
                rtp_pos = 0
            elif conn_timing == "ntp" and not flags & RECORD_NTP_VALID:
                # The sender's time went missing mid-stream (it cannot,
                # once reported; said if it does) - the frame keeps the
                # timeline through its RTP timestamp instead.
                self.telemetry.count("ntpMissing")
            # The RTP timeline, unwrapped, in seconds from this
            # connection's first frame.
            step = (rtp_ts - rtp_prev) & 0xFFFFFFFF
            if step >= 0x80000000:
                step -= 0x100000000
            rtp_pos += step
            rtp_prev = rtp_ts
            if conn_timing == "ntp" and flags & RECORD_NTP_VALID:
                at = ntp_ns / 1e9
            else:
                at = conn_wall + rtp_pos / RTP_CLOCK
            if self.epoch is None:
                self.epoch = at
            slot = int(round((at - self.epoch) * FPS))
            if slot < next_index:
                self.telemetry.count("frameEarly")
                continue
            gap = slot - next_index
            if gap > 0:
                if gap <= GRID_DUP_MAX_S * FPS and last_yuv is not None:
                    self.telemetry.count("frameDup", gap)
                    for filled in range(next_index, slot):
                        yield filled, filled / FPS, last_yuv
                else:
                    self.telemetry.count("frameGap")
            yuv = np.frombuffer(buffer, np.uint8).reshape(
                height * 3 // 2, width)
            yield slot, slot / FPS, yuv
            last_yuv = yuv
            next_index = slot + 1

    def stop(self) -> None:
        if self.proc is not None:
            self.proc.kill()


class PoseWorker(threading.Thread):
    """Pose at its view's cadence, never allowed to block the decode.

    `view` names the stream this worker poses (`GpuPose.step`'s view; None
    is the body's) and `stage` the telemetry stage its steps time. A worker
    without an assembler - the face view's - hands its rows to `on_pose`
    only: the assembler and the descriptors are the body's.
    """

    def __init__(self, pose, assembler: RowAssembler | None, lock: threading.Lock,
                 telemetry: Telemetry, on_row=None,
                 queue_depth: int | None = None, on_pose=None,
                 view: str | None = None, stage: str = "pose",
                 dropped_counter: str = "poseDropped"):
        super().__init__(daemon=True)
        self.pose = pose
        self.assembler = assembler
        self.lock = lock
        self.telemetry = telemetry
        self.view = view
        self.stage = stage
        self.dropped_counter = dropped_counter
        # Every real pose row in slot order, with its flags and the frame
        # size, for the analysis process (the `pose` message of
        # analysis/protocol.md): the interpolated rows the assembler makes
        # would fake the sample density its consumers key on.
        self.on_pose = on_pose
        self.frame_size: tuple[int, int] | None = None
        # Sees every row this worker hands the assembler - posed, dropped or
        # errored - with the wall clock attached: the capture's poses.jsonl.
        self.on_row = on_row
        # Depth 2 shipped on the L4. On Blackwell the measured drops at
        # depth 2 were burst- and lock-wait-driven with the average cycle
        # under budget, so a deeper queue absorbs them; the price is
        # staleness, bounded at depth x the pose interval (4 x 111 ms at
        # 9 fps).
        depth = (queue_depth if queue_depth is not None
                 else int(os.environ.get("POSE_QUEUE_DEPTH", "0") or "0"))
        self.queue: queue.Queue = queue.Queue(
            maxsize=depth if depth > 0 else POSE_QUEUE_DEPTH)
        self.stopping = threading.Event()
        # Rows reach the assembler in slot order, whatever order they finish
        # in. A drop is known the instant the queue refuses it, while the
        # slots queued before it are still being inferred; handing the
        # dropped row over at once used to move the assembler's clock past
        # slots that had not arrived, and the frames under those slots were
        # decided with their pose missing - poseless where the whole track
        # would have snapped or bridged - at a cost of about half a second
        # of descriptors per drop.
        self._order: deque[int] = deque()
        self._finished: dict[int, tuple[dict, dict]] = {}
        self._release_lock = threading.Lock()

    def submit(self, rgb: np.ndarray, index: int, at_s: float) -> None:
        with self._release_lock:
            self._order.append(index)
        try:
            self.queue.put_nowait((rgb, index, at_s))
        except queue.Full:
            # The clock must advance even when the pose is dropped, or the
            # assembler would wait forever for a decision that never comes -
            # but only once the slots ahead of it have reported.
            self.telemetry.count(self.dropped_counter)
            row = {"frame": index, "atS": round(at_s, 4), "keypoints": None}
            self._finish(index, row, {"dropped": True})

    def _finish(self, index: int, row: dict, flags: dict) -> None:
        """Bank one slot's row and release every row that is now in order."""
        with self._release_lock:
            self._finished[index] = (row, flags)
            ready = []
            while self._order and self._order[0] in self._finished:
                ready.append(self._finished.pop(self._order.popleft()))
        for ready_row, ready_flags in ready:
            if self.assembler is not None:
                with self.lock:
                    self.assembler.push_pose(ready_row)
            if self.on_pose is not None:
                try:
                    self.on_pose(ready_row, ready_flags, self.frame_size)
                except Exception:  # noqa: BLE001 - a sink must not stall the pose
                    self.telemetry.count("poseRowSinkErrors")
            self._record(ready_row, **ready_flags)

    def _record(self, row: dict, **flags) -> None:
        if self.on_row is None:
            return
        try:
            self.on_row({**row, "wallS": round(time.time(), 3), **flags})
        except Exception:  # noqa: BLE001 - a sink must not stall the pose
            self.telemetry.count("poseRowSinkErrors")

    def run(self) -> None:
        while not self.stopping.is_set():
            try:
                rgb, index, at_s = self.queue.get(timeout=0.25)
            except queue.Empty:
                continue
            flags: dict = {}
            if self.frame_size is None and hasattr(rgb, "shape"):
                self.frame_size = (int(rgb.shape[1]), int(rgb.shape[0]))
            try:
                with self.telemetry.time_stage(self.stage):
                    if self.view is None:
                        row = self.pose.step(rgb, index, at_s)
                    else:
                        row = self.pose.step(rgb, index, at_s, view=self.view)
            except Exception as error:  # noqa: BLE001 - said aloud, survived
                # An uncaught step error would kill this thread and the rest
                # of the session would report only runaway poseDropped (a
                # full boot was lost to exactly that). Count it, advance the
                # clock keypointless, keep serving.
                self.telemetry.count("poseErrors")
                print(f"pose step failed at {at_s:.1f}s: {error!r}",
                      flush=True)
                row = {"frame": index, "atS": round(at_s, 4),
                       "keypoints": None}
                flags = {"error": repr(error)}
            self._finish(index, row, flags)


# The booted GPU pose is process-wide: boot moves gigabytes and takes
# minutes cold, while the model itself carries no session state (what does -
# scenery, the identity anchor, the detect cache - is reset on reuse). The
# lock is what lets a /produce arriving mid-/warmup join that boot instead
# of duplicating VRAM and the prefetch.
_GPU_POSE_LOCK = threading.Lock()
_GPU_POSE: dict = {"pose": None}


def acquire_gpu_pose(args, telemetry: Telemetry) -> GpuPose:
    with _GPU_POSE_LOCK:
        pose = _GPU_POSE["pose"]
        if pose is None:
            pose = GpuPose(device=args.device, telemetry=telemetry)
            pose.boot()
            _GPU_POSE["pose"] = pose
        else:
            pose.reset_session_state()
        return pose


# The descriptor arithmetic's process (workload/pixel/descriptor_process.py)
# is process-wide too: started once, at the warm-up or with the first
# session, and handed to each session with its worker reset, so no frame
# pair or fitted axis of one session is there for the next.
_DESCRIPTORS_LOCK = threading.Lock()
_DESCRIPTORS: dict = {"process": None}


def acquire_descriptors(telemetry: Telemetry) -> DescriptorProcess:
    with _DESCRIPTORS_LOCK:
        process = _DESCRIPTORS["process"]
        if process is None:
            started = time.monotonic()
            process = DescriptorProcess(telemetry=telemetry)
            telemetry.boot_phase("descriptorsReady", started)
            _DESCRIPTORS["process"] = process
        else:
            process.telemetry = telemetry
            process.reset()
        return process


def gpu_pose_state() -> str:
    """What a /produce arriving now will find: "ready" when the process-wide
    pose is booted and nobody is mid-boot, "booting" otherwise (a cold
    instance, or a /warmup still moving weights that the session will join)."""
    if _GPU_POSE["pose"] is not None and not _GPU_POSE_LOCK.locked():
        return "ready"
    return "booting"


# The audio classifier (workload/audio/ced.py): one ced.cpp context per
# process, loaded on first use and warmed with a second of silence, shared by
# every session the way the pose model is. Single-threaded by construction;
# only the session's audio thread calls it.
_AUDIO_LOCK = threading.Lock()
_AUDIO: dict = {"classifier": None}


def acquire_audio_classifier(telemetry: Telemetry):
    with _AUDIO_LOCK:
        classifier = _AUDIO["classifier"]
        if classifier is None:
            from ced import CedEngine  # noqa: PLC0415 - the library is optional
            started = time.monotonic()
            classifier = CedEngine()
            classifier.classify(np.zeros(16_000, dtype=np.float32))
            telemetry.boot_phase("audioReady", started)
            print(f"audio: {classifier.version} from {classifier.library_path}",
                  flush=True)
            _AUDIO["classifier"] = classifier
        return classifier


# The second audio tagger (workload/audio/beats.py): one BEATs engine per
# window it reads (--beats-windows-s), the checkpoint loaded into each, once
# per process - by the boot's prewarm on a slot, else by the first session -
# and shared by every session the way the classifier above is; only a
# session's tagger thread calls them. A tagger that fails to load is said
# aloud and counted (`beatsLoadFailed`), once, and the sessions run without
# it: the classifier and everything else are unaffected.
_BEATS_LOCK = threading.Lock()
_BEATS: dict = {"engines": None, "failed": None}


def parse_beats_windows(text: str) -> tuple[float, ...]:
    """--beats-windows-s: comma-separated seconds, each window once, in the
    order given (the first is `hello.beatsWindowS`)."""
    windows: list[float] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            window_s = float(token)
        except ValueError:
            raise argparse.ArgumentTypeError(f"not a number of seconds: {token!r}") from None
        if not (np.isfinite(window_s) and window_s > 0.0):
            raise argparse.ArgumentTypeError(f"not a window length: {token!r}")
        if window_s not in windows:
            windows.append(window_s)
    if not windows:
        raise argparse.ArgumentTypeError("no window")
    return tuple(windows)


def acquire_beats_engines(args, telemetry: Telemetry):
    """The process-wide engines, one per window in `args.beats_windows_s`
    and in that order, or None when the tagger could not be loaded."""
    with _BEATS_LOCK:
        engines = _BEATS["engines"]
        if engines is None and _BEATS["failed"] is None:
            started = time.monotonic()
            try:
                from beats import BeatsEngine  # noqa: PLC0415 - torch, only when asked for
                loaded = []
                for window_s in getattr(args, "beats_windows_s", None) or TAGGER_WINDOWS_S:
                    engine = BeatsEngine(window_s=window_s,
                                         device=args.beats_device,
                                         threads=args.beats_threads or None,
                                         telemetry=telemetry)
                    engine.tag(np.zeros(engine.window_samples, dtype=np.float32))
                    loaded.append(engine)
            except Exception as error:  # noqa: BLE001 - said aloud, sessions go on
                _BEATS["failed"] = repr(error)
                telemetry.count("beatsLoadFailed")
                print(f"audio: second tagger unavailable: {error!r}", flush=True)
                return None
            telemetry.boot_phase("beatsReady", started)
            engines = tuple(loaded)
            first = engines[0]
            print(f"audio: {first.version} on {first.device}"
                  f"{' as a graph' if first.graphed else ''}"
                  f"{f', {first.threads} threads' if first.threads else ''}"
                  f", windows {', '.join(f'{e.window_samples / 16_000:g}' for e in engines)} s",
                  flush=True)
            _BEATS["engines"] = engines
        return engines


class BootKeepalive:
    """Keeps a /produce SSE response alive while Session() waits for the boot.

    A cold instance takes tens of seconds to boot the pose model, and the
    first /produce to arrive into that boot blocks in Session() (on the GPU
    pose lock) with the 200 already sent and nothing else on the wire. The
    FemLed server's client and Cloud Run's front end both give up on a
    silent stream: the client's headers timeout expired mid-boot in the
    2026-09-03 session and the abandoned request kept the busy lock, so
    every retry met a 409. This writes a `hello` event the moment the
    headers are out (state "ready" or "booting", so the client knows which
    wait it is in) and an SSE comment every `interval_s` from a helper
    thread until stop(), which the handler calls once the session exists.
    A client that leaves during the boot is noticed (`failed`), logged, and
    then handled by the pump's own broken-pipe path.
    """

    def __init__(self, wfile, interval_s: float = 5.0):
        self.wfile = wfile
        self.interval_s = interval_s
        self.failed = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def hello(self, state: str) -> None:
        self._write(f"data: {json.dumps({'kind': 'hello', 'state': state})}\n\n".encode())

    def start(self) -> "BootKeepalive":
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=self.interval_s + 1.0)
            self._thread = None

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            if not self._write(b": keepalive\n\n"):
                return

    def _write(self, data: bytes) -> bool:
        try:
            self.wfile.write(data)
            self.wfile.flush()
            return True
        except (BrokenPipeError, ConnectionResetError, OSError):
            self.failed = True
            return False


def capture_dir(sink_dir: str, run_name: str) -> Path:
    """Where a session's capture lands.

    A named run gets its own directory: the capture files open in append
    mode, so back-to-back named sessions on one warm instance would
    otherwise interleave their rows in a single poses.jsonl. Unnamed
    sessions keep writing to the sink dir itself, as the local loop and the
    equivalence gate expect.
    """
    if run_name and not RUN_NAME.match(run_name):
        raise ValueError(f"run name {run_name!r} is not a path segment")
    root = Path(sink_dir)
    return root / run_name if run_name else root


def open_record(args, telemetry: Telemetry,
                records: "RecordKeeper | None" = None) -> Record | None:
    """The record a leased session writes (record.py), from what the
    /produce handler put on the args (`args.record`: the lease's prefix and
    part length, the slot's bucket, the session id). None without one; a
    record that cannot be opened is said aloud and the session runs
    without it, counted, rather than not at all.

    With `records` (the slot's RecordKeeper) the record is the lease's:
    the session's next production run under the same prefix gets the same
    open record, so a window has one writer and hello.json and
    summary.json are written once. Without one (a test, the flat tools)
    the record is this run's alone.
    """
    spec = getattr(args, "record", None)
    if not isinstance(spec, dict) or not spec.get("prefix") or not spec.get("bucket"):
        return None
    bucket, prefix = str(spec["bucket"]), str(spec["prefix"])
    directory = Path(args.sink_dir) / "record" / str(spec.get("sessionId") or "session")
    provenance = {
        "imageVersion": os.environ.get("TEE_IMAGE_VERSION") or None,
        "imageCommit": os.environ.get("TEE_IMAGE_COMMIT") or None,
        "slot": os.environ.get("SLOT_NAME") or None,
    }

    def make() -> Record:
        record = Record(directory, bucket, prefix,
                        str(spec.get("sessionId") or ""),
                        part_s=int(spec.get("partSeconds") or DEFAULT_PART_S),
                        telemetry=telemetry, provenance=provenance)
        record.hello()
        return record

    try:
        if records is not None:
            return records.open(bucket, prefix, make)
        return make()
    except Exception as error:  # noqa: BLE001 - said aloud, counted
        telemetry.count("recordErrors")
        print(f"record: could not open {bucket}/{prefix}: {error!r}", flush=True)
        return None


class Session:
    """One stream, start to stop - or two.

    With `args.face_stream` (a fixed camera behind the user as the stream,
    the phone's own camera as the face stream) the session reads both: the
    body view is everything a session was - pose, descriptors, the analysis
    messages, the returned view - and the face view is decoded beside it,
    posed at the face cadence (the body's, or --face-pose-fps) through the
    same model, drawn as an inset over the view (overlay.py) and sent to
    the analysis as `facePose` rows; the two are lined up on one clock
    (sync.py). `args.audio_stream` names the stream whose audio track
    --audio reads: the phone's, when both are present, since it is the one
    near the user's face. Two views need the GPU pose; a sideload session
    reads the body alone.
    """

    def __init__(self, args, telemetry: Telemetry,
                 records: RecordKeeper | None = None):
        self.args = args
        self.telemetry = telemetry
        # The slot's open records (record.RecordKeeper), when serving: the
        # record this run writes is the lease's and outlives the run.
        self.records = records
        if args.pose == "sideload":
            self.pose = SideloadPose(Path(args.track), telemetry)
            started = time.monotonic()
            self.pose.boot()
        else:
            started = time.monotonic()
            self.pose = acquire_gpu_pose(args, telemetry)
        telemetry.boot_phase("poseReady", started)
        face_stream = getattr(args, "face_stream", "") or ""
        if face_stream and args.pose != "gpu":
            print("face view: needs --pose gpu; reading the body view alone",
                  flush=True)
            face_stream = ""
        if face_stream == args.stream:
            face_stream = ""  # one camera is one view
        self.face_stream = face_stream
        # A lone stream read as the face (a single front camera + mic, the
        # external live path): the lease named `views=["face"]` and there
        # is no second stream, so the primary decode loop poses this one
        # stream as the `face` view - one clock, no body view, no body
        # motion descriptors. The default `["body"]` is the body view every
        # session was. A face view beside a body one is the two-camera path
        # above (`face_stream`), which a lone-face lease does not take.
        views = tuple(getattr(args, "views", None) or ("body",))
        self.face_only = views == ("face",) and not self.face_stream
        # Whether this session has a face view at all, by either path.
        has_face = bool(self.face_stream) or self.face_only
        # The face view shown, when it is not the phone's: the connector's
        # front-facing camera (`args.face_view_stream`, producer
        # external_view_args), decoded on its own for the inset alone. The
        # face keypoints and the microphone stay the phone's
        # (`face_stream`) whatever is shown. Empty, and nothing more runs,
        # unless a face source is attached.
        face_view_stream = getattr(args, "face_view_stream", "") or ""
        if not face_stream or face_view_stream in ("", face_stream, args.stream):
            face_view_stream = ""
        self.face_view_stream = face_view_stream
        self.audio_stream = getattr(args, "audio_stream", "") or args.stream
        # The two views' clocks, on this host's wall clock - the scale the
        # decoders' sender-time epochs are on (sync.py).
        self.sync = ViewSync(clock=time.time) if face_stream else None

        # Pose cadence, per view, and the interpolation bridge the body's
        # needs: the bridge scales with the pose interval (1.3x of it, at
        # least 0.35 s). The face view follows the body's cadence unless
        # --face-pose-fps says otherwise.
        pose_fps = float(getattr(args, "pose_fps", None)
                         or DEFAULT_POSE_FPS)
        self.picker = CadencePicker(FPS, pose_fps)
        self.pose_fps = self.picker.pose_fps
        self.face_pose_fps = CadencePicker(
            FPS, float(getattr(args, "face_pose_fps", None)
                       or self.pose_fps)).pose_fps
        if self.face_only:
            # A lone face view is the session's one stream, posed at the
            # face's cadence: the only cadence the session has.
            self.picker = CadencePicker(FPS, self.face_pose_fps)
            self.pose_fps = self.picker.pose_fps
        bridge_s = max(0.35, 1.3 * self.picker.interval_s)
        self.assembler = RowAssembler(FPS, bridge_s=bridge_s)
        self.assembler_lock = threading.Lock()
        # The descriptor arithmetic, in its own process (a lone face view
        # has no body to measure, and asks for none).
        self.descriptors = (None if self.face_only
                            else acquire_descriptors(telemetry))
        self.run_name = getattr(args, "run", "") or ""
        # A leased session's record (record.py): the lease named the
        # prefix, the slot's tee-env the bucket; every stream goes there
        # as 30-second parts. Without one the capture is the flat files.
        # The record is the lease's (open_record, RecordKeeper); this run
        # is one of its runs, with its own runs/<id>/ files in it.
        self.record = open_record(args, telemetry, records)
        self.run_id = (self.record.begin_run(self.run_name or None)
                       if self.record is not None else None)
        self.capture = Capture(capture_dir(args.sink_dir, self.run_name),
                               record=self.record, run_id=self.run_id)
        self.summary: dict | None = None
        # Why run() ended early, if it did not end on its own terms: said
        # over the /produce stream as an `error` event ahead of the summary.
        self.error: str | None = None
        self.poster = (Poster(args.post_url, telemetry,
                              signer=getattr(args, "reading_signer", None))
                       if args.post_url else None)
        self.post_interval_s = float(
            getattr(args, "post_interval_s", 1.0) or 1.0)
        # The face frames' cadence asked of the analysis (protocol.md
        # `faceFrameIntervalS`), None for none: only with a face view and
        # a post URL, since the frames go nowhere else.
        face_interval = float(getattr(args, "face_frame_interval_s", 0.0) or 0.0)
        self.face_frame_interval_s = (face_interval if face_interval > 0
                                      and self.poster is not None else None)
        self.stopping = threading.Event()
        # The live view (overlay.py): None unless a publish URL is
        # configured, in which case it runs on its own thread and taps the
        # decode and the full pose result through offer_*.
        record = (self.capture.directory / "overlay.mp4"
                  if getattr(args, "overlay_record", False) else None)
        self.overlay = build_renderer(args, telemetry, source_fps=FPS,
                                      record_path=record, sync=self.sync)
        # The audio stage (workload/audio/audio_stage.py): the stream's
        # audio track, if it has one, classified and measured in this
        # process; its numbers go over the same socket. The classifier is
        # loaded here, before the link, so a missing library fails the
        # session before anything else is up.
        self.stream_at_s: float | None = None
        # The views' decoders, once run() has made them (views()).
        self.decoder: Decoder | None = None
        self.face_decoder: Decoder | None = None
        self.face_view_decoder: Decoder | None = None
        self.audio_classifier = (acquire_audio_classifier(telemetry)
                                 if getattr(args, "audio", False) else None)
        # The second tagger rides on the audio stage (--beats with --audio):
        # one engine per window it reads, the first window's first.
        self.beats_engines = (acquire_beats_engines(args, telemetry)
                              if self.audio_classifier is not None
                              and getattr(args, "beats", False) else None)
        beats = self.beats_engines[0] if self.beats_engines else None
        self.audio: AudioStage | None = None
        # The analysis process (analysis/protocol.md). Keypoints,
        # descriptors and audio measurements go out; readings, records, HUD
        # text, gauges and segment requests come back through _on_analysis.
        # Opened last so a session that fails to reach it has nothing else
        # to tear down.
        # `sessionId`: the lease's session (the record's), or this run's
        # id: what a reconnect names to take the analysis's session up
        # again after a broken link (analysis/protocol.md `resume`).
        record_spec = getattr(args, "record", None)
        session_id = (str(record_spec.get("sessionId"))
                      if isinstance(record_spec, dict) and record_spec.get("sessionId")
                      else (self.run_id or self.run_name or uuid.uuid4().hex))
        hello = dict(
            fps=FPS, poseFps=self.pose_fps,
            postIntervalS=self.post_interval_s,
            run=self.run_name or None,
            sessionId=session_id,
            audio=self.audio_classifier is not None,
            audioModel=(self.audio_classifier.version
                        if self.audio_classifier is not None else None),
            # The classifier's whole label table, once, in the order the
            # `all` vectors of the audio and segment messages follow.
            audioLabels=(list(getattr(self.audio_classifier, "labels", ()))
                         if self.audio_classifier is not None else None),
            # The second tagger, when it runs: its classes once, by AudioSet
            # ontology id in the order its `beats` messages' scores follow,
            # and the windows it reads (`beatsWindowS` the first, as when it
            # read one).
            beats=beats is not None,
            beatsModel=(beats.version if beats is not None else None),
            beatsClassIds=(list(beats.class_ids) if beats is not None else None),
            beatsWindowS=(beats.window_samples / 16_000 if beats is not None else None),
            beatsWindowsS=([engine.window_samples / 16_000 for engine in self.beats_engines]
                           if beats is not None else None),
            beatsHopS=(args.beats_hop_s if beats is not None else None),
            beatsEmbeddingSize=(beats.embedding_size if beats is not None else None),
            views=(["face"] if self.face_only
                   else (["body", "face"] if self.face_stream else ["body"])),
            facePoseFps=(self.face_pose_fps if has_face else None),
            faceView=(("connector" if self.face_view_stream else "phone")
                      if has_face else None),
            faceFrameIntervalS=(self.face_frame_interval_s
                                if has_face else None))
        self._relink_lock = threading.Lock()
        self._relink_thread: threading.Thread | None = None
        try:
            self.analysis = open_link(
                getattr(args, "analysis_socket", "") or "",
                self._on_analysis, self._on_analysis_error, **hello)
        except Exception as error:
            # A session that never starts still ends its run in the record
            # (runs/<id>/summary.json says why); the record is the lease's
            # and closes with it. A run's own record (no keeper) closes.
            if self.record is not None:
                self.record.end_run(self.run_id, {"error": repr(error)})
                if records is None:
                    self.record.close({"ended": "error", "error": repr(error)},
                                      timeout_s=5.0)
            raise
        if self.analysis.connected:
            ready = self.analysis.ready or {}
            print(f"analysis: {ready.get('version', '?')} "
                  f"({ready.get('modelVersion', '?')}) on "
                  f"{args.analysis_socket}", flush=True)
        if self.record is not None:
            # runs/<id>/hello.json: the run as the two processes agreed
            # it, the analysis's versions and constants with it, the
            # sources and views of this production.
            self.record.run_hello(
                self.run_id,
                hello={key: value for key, value in hello.items() if key != "run"},
                ready=(self.analysis.ready if self.analysis.connected else None),
                sources=self._record_sources())
            self.record.telemetry_from(telemetry)
        if self.audio_classifier is not None:
            self.audio = AudioStage(
                AudioSource(self.audio_stream, telemetry,
                            realtime=args.pose == "gpu", stopping=self.stopping),
                self.audio_classifier, self._to_analysis, telemetry,
                stream_clock=lambda: self.stream_at_s,
                taggers=([(engine.window_samples / 16_000, engine)
                          for engine in self.beats_engines] if beats is not None else None),
                tagger_hop_s=args.beats_hop_s if beats is not None else 1.0)

    def _to_analysis(self, message: dict) -> None:
        """A message to the analysis process, and to the record when it is
        one of the kinds the record keeps (frame, audio, beats, segment).
        Called from the decode thread, the audio stage and its tagger
        thread; the link and the record each serialise their writes."""
        self.analysis.send(message)
        capture = getattr(self, "capture", None)
        if capture is not None:
            capture.outbound(message)

    def _record_sources(self) -> dict:
        """hello.json's account of the sources: which camera each view is,
        so a reader knows what `poses/` and `faces/` are pictures of."""
        if self.face_only:
            # The lone stream is the face view; there is no body.
            return {
                "poses": None,
                "faces": {"view": "face", "stream": self.args.stream,
                          "poseFps": self.pose_fps},
                "audio": {"stream": self.audio_stream} if self.audio_classifier else None,
            }
        return {
            "poses": {"view": "body", "stream": self.args.stream,
                      "poseFps": self.pose_fps},
            "faces": ({"view": "face", "stream": self.face_stream,
                       "poseFps": self.face_pose_fps} if self.face_stream else None),
            "audio": {"stream": self.audio_stream} if self.audio_classifier else None,
        }

    # -- what comes back from the analysis process ---------------------------

    def _on_analysis(self, message: dict) -> None:
        """One message from the analysis process, on the link's reader
        thread. Records go to the capture and the session's event stream,
        readings also to the trainer; gauges to the telemetry; `hud` text
        is accepted and dropped (the view carries no lettering). Nothing
        here looks inside the bodies."""
        kind = message.get("kind")
        if kind == "post":
            body = message.get("body")
            if not isinstance(body, dict):
                return
            self.capture.post(body)
            # Also down the SSE: the capture dir dies with the instance and
            # the session driver's transcript is how readings leave it.
            self.telemetry.emit("post", body)
            if self.poster is not None:
                self.poster.post(body)
        elif kind == "onset":
            at_s = message.get("atS")
            if isinstance(at_s, (int, float)):
                self.capture.onset(float(at_s))
                self.telemetry.emit("onset", {"atS": round(float(at_s), 3)})
        elif kind == "event":
            from_s, to_s = message.get("fromS"), message.get("toS")
            if isinstance(from_s, (int, float)) and isinstance(to_s, (int, float)):
                self.capture.event(float(from_s), float(to_s))
        elif kind == "payload":
            payload = message.get("payload")
            if isinstance(payload, dict):
                self.capture.payload(payload)
                self.telemetry.emit("payload", payload)
                self.telemetry.count("payloads")
        elif kind == "hud":
            # Accepted and not drawn: the view carries no lettering any
            # more (overlay.py); the message stays in the protocol until
            # the analysis module stops sending it (analysis/protocol.md).
            pass
        elif kind == "gauges":
            values = message.get("values")
            if isinstance(values, dict):
                for name, value in values.items():
                    if isinstance(value, (int, float)):
                        self.telemetry.gauge(str(name), float(value))
        elif kind == "log":
            # The analysis's own words (a handler that failed, a design
            # mismatch): to stdout, and to the record's `log` stream, since
            # stdout leaves the enclave with nobody to read it.
            text = str(message.get("text", ""))
            print(f"analysis: {text}", flush=True)
            self._log_line("analysis", text)
        elif kind == "classify":
            # A span of the audio history to measure (audio_stage.segment):
            # queued for the audio thread, the only one that may touch the
            # samples or the classifier. Without an audio stage the answer
            # is an error, never a guess.
            if self.audio is not None:
                self.audio.request(message)
            else:
                self._to_analysis({"kind": "segment", "id": message.get("id"),
                                   "error": "no-audio"})
        elif kind == "vocal":
            # One judgement of the analysis's vocal side (protocol.md):
            # the record's, never the session's event stream.
            row = message.get("row")
            if isinstance(row, dict):
                self.capture.vocal(row)
        elif kind == "face":
            # A face frame for the user's own display (protocol.md): to the
            # trainer alone, beside the readings. Not the capture's or the
            # record's (the reading's `face` object is there once a
            # second) and not the session's event stream.
            body = message.get("body")
            if isinstance(body, dict) and self.poster is not None:
                self.poster.post_face(body)

    def _on_analysis_error(self, text: str) -> None:
        """The link's word on a failure: a send that failed (the analysis
        closed its end, or died), a message a handler could not take, a
        line that was not JSON. Counted, printed, kept in the record, and
        a broken link is reconnected from here (_relink)."""
        self.telemetry.count("analysisErrors")
        print(text, flush=True)
        self._log_line("producer", text)
        if getattr(self.analysis, "broken", False) and not self.stopping.is_set():
            self._relink()

    def _log_line(self, source: str, text: str) -> None:
        """One line for the record's `log` stream (record.py): what the
        two processes said about a failure, with the wall clock, so a
        session that lost its readings can be read afterwards."""
        capture = getattr(self, "capture", None)
        if capture is not None:
            capture.log(source, text)

    def _relink(self) -> None:
        """Reconnect the analysis link, once at a time, on its own thread:
        the reader thread that reports the break must not block on it."""
        with self._relink_lock:
            if self._relink_thread is not None and self._relink_thread.is_alive():
                return
            self._relink_thread = threading.Thread(
                target=self._relink_loop, name="analysis-relink", daemon=True)
            self._relink_thread.start()

    def _relink_loop(self) -> None:
        """Try again after 1, 2, 5, then every 10 s until the link is back
        or the session ends. Each attempt is one `analysis` event on the
        session's stream (lost, then resumed or restarted) and one line in
        the record, so the trainer and the record know the readings'
        gap for what it was."""
        link = self.analysis
        waits = [1.0, 2.0, 5.0]
        attempt = 0
        self.telemetry.emit("analysis", {"state": "lost", "attempt": attempt})
        while not self.stopping.is_set() and getattr(link, "broken", False):
            wait_s = waits[attempt] if attempt < len(waits) else 10.0
            if self.stopping.wait(wait_s):
                return
            attempt += 1
            try:
                ready = link.reconnect()
            except Exception as error:  # noqa: BLE001 - said aloud, tried again
                self.telemetry.count("analysisReconnectFailures")
                text = f"analysis reconnect {attempt} failed: {error!r}"
                print(text, flush=True)
                self._log_line("producer", text)
                self.telemetry.emit("analysis", {"state": "lost", "attempt": attempt,
                                                 "error": str(error)[:200]})
                continue
            resumed = ready.get("resumed") is True
            self.telemetry.count("analysisReconnects")
            if not resumed:
                self.telemetry.count("analysisRestarts")
            state = "resumed" if resumed else "restarted"
            text = (f"analysis link back after {attempt} attempt(s): the session "
                    f"{'resumed where it was' if resumed else 'started over (the analysis had not kept it)'}; "
                    f"{link.dropped} message(s) dropped meanwhile")
            print(text, flush=True)
            self._log_line("producer", text)
            self.telemetry.emit("analysis", {"state": state, "attempt": attempt,
                                             "dropped": link.dropped})
            return

    # -- what goes to it -----------------------------------------------------

    def _on_pose(self, row: dict, flags: dict,
                 frame_size: tuple[int, int] | None) -> None:
        """Every real pose row, from the pose worker."""
        self.analysis.send({
            "kind": "pose",
            "frame": row["frame"],
            "atS": row["atS"],
            "keypoints": row.get("keypoints"),
            "dropped": bool(flags.get("dropped")),
            "error": bool(flags.get("error")),
            "frameSize": list(frame_size) if frame_size else None,
        })

    def _on_face_pose(self, row: dict, flags: dict,
                      frame_size: tuple[int, int] | None) -> None:
        """Every real face-view pose row, from the face pose worker: the
        `facePose` message, with the body view's moment for it, how many
        people the detector found in the frame and whether it could tell
        which of them is the one the view follows. With a lone face view
        (face_only) the face is the only clock, so bodyAtS is its own atS."""
        body_at_s = (row["atS"] if self.face_only
                     else (self.sync.body_at_s(row["atS"]) if self.sync else None))
        people = row.get("people")
        self.analysis.send({
            "kind": "facePose",
            "frame": row["frame"],
            "atS": row["atS"],
            "bodyAtS": round(body_at_s, 4) if body_at_s is not None else None,
            "keypoints": row.get("keypoints"),
            "dropped": bool(flags.get("dropped")),
            "error": bool(flags.get("error")),
            "frameSize": list(frame_size) if frame_size else None,
            "people": int(people) if people is not None else None,
            "identityUnresolved": bool(row.get("identityUnresolved")),
        })

    def _clock_view(self, clock, decoder: "Decoder", at_s: float) -> None:
        """Place one view on the shared clock from its decoder: anchored on
        the sender-time epoch when the view has one, estimated from
        arrivals otherwise (sync.py)."""
        if decoder.timing == "ntp" and decoder.epoch is not None:
            if not clock.anchored or clock.offset != decoder.epoch:
                clock.anchor(decoder.epoch)
            clock.note(at_s)
            return
        if clock.anchored:
            clock.anchor(None)
        clock.note(at_s)

    def _face_loop(self, decoder: "Decoder", worker: "PoseWorker") -> None:
        """The face view's decode: frames to the overlay, the face
        cadence's to its pose worker, its clock kept. On its own thread;
        ends with the session or the stream."""
        # The face cadence's slots on distinct frames: a phone uploading
        # fewer than 30 fps arrives conformed to the grid with repeats,
        # and a pick that lands on one moves to the next frame that
        # differs (cadence.FreshPicker); each move is counted.
        picker = FreshPicker(CadencePicker(FPS, self.face_pose_fps))
        deferred = 0
        width = None
        # With the connector's camera as the face view, the phone's frames
        # are the keypoints' alone: the inset and the face clock are the
        # face view decoder's (_face_view_loop).
        shown = not self.face_view_stream
        try:
            for index, at_s, yuv in decoder.frames():
                if self.stopping.is_set():
                    break
                if shown:
                    self._clock_view(self.sync.face, decoder, at_s)
                self.telemetry.count("faceFramesIn")
                if width is None:
                    width = yuv.shape[1]
                if shown and self.overlay is not None:
                    self.overlay.offer_face_frame(index, at_s, yuv)
                taken = picker.take(index, yuv)
                if picker.deferred != deferred:
                    deferred = picker.deferred
                    self.telemetry.count("facePoseRepeatDeferred")
                if taken:
                    with self.telemetry.time_stage("faceRgb"):
                        rgb = cv2.cvtColor(
                            yuv.reshape(-1, width), cv2.COLOR_YUV2RGB_I420)
                    worker.submit(rgb, index, at_s)
        except Exception as error:  # noqa: BLE001 - said aloud; the body goes on
            self.telemetry.count("faceViewErrors")
            print(f"face view failed: {error!r}", flush=True)
        finally:
            decoder.stop()

    def _face_view_loop(self, decoder: "Decoder") -> None:
        """The connector's front-facing camera as the face view: its frames
        to the overlay's inset and its clock kept, nothing else - no pose,
        no descriptors, no analysis. On its own thread; ends with the
        session or the stream. The frames are paired with the body view
        by their own sender time (the connector's capture clock), so a
        picture that went through OBS shows the moment OBS emitted it, a
        loop's latency behind the body view."""
        try:
            for index, at_s, yuv in decoder.frames():
                if self.stopping.is_set():
                    break
                self._clock_view(self.sync.face, decoder, at_s)
                self.telemetry.count("faceViewFramesIn")
                if self.overlay is not None:
                    self.overlay.offer_face_frame(index, at_s, yuv)
        except Exception as error:  # noqa: BLE001 - said aloud; the body goes on
            self.telemetry.count("faceViewErrors")
            print(f"face view (connector) failed: {error!r}", flush=True)
        finally:
            decoder.stop()

    def _gauges(self, at_s: float, wall_start: float,
                queued: int) -> None:
        wall = time.monotonic() - wall_start
        self.telemetry.gauge("streamS", at_s)
        self.telemetry.gauge("realtimeFactor",
                             at_s / wall if wall > 0 else 0.0)
        self.telemetry.gauge("e2eLagS", wall - at_s)
        self.telemetry.gauge("descriptorsQueued", queued)

    def _observe(self, frames: list) -> None:
        """Decided frames, in order, through the descriptors and over the
        socket: each a `(row, luma)`. Runs on the descriptors thread, which
        hands them to the descriptor process (the last place a frame's
        pixels are read) and waits for their numbers."""
        started = time.monotonic()
        steps = getattr(self.descriptors, "steps", None)
        measured = (steps(frames) if steps is not None
                    else [self.descriptors.step(row, gray) for row, gray in frames])
        each = (time.monotonic() - started) / len(frames)
        self.telemetry.gauge("descriptorsBatch", len(frames))
        for (row, _), (fast, slow) in zip(frames, measured):
            self.telemetry.observe("descriptors", each)
            # How far behind the newest decoded frame this one's
            # descriptors leave: the wait in the queue and the stage's own
            # time.
            if self.stream_at_s is not None:
                self.telemetry.gauge(
                    "descriptorsLagS",
                    round(self.stream_at_s - float(row["atS"]), 3))
            self._to_analysis({
                "kind": "frame",
                "frame": row["frame"],
                "atS": row["atS"],
                "keypoints": row.get("keypoints"),
                "fast": fast.as_json() if fast is not None else None,
                "slow": slow.as_json() if slow is not None else None,
            })

    def _observe_loop(self, work: queue.Queue) -> None:
        ended = False
        while not ended:
            frames = [work.get()]
            # Whatever else is waiting goes with it, up to a batch: one
            # write to the descriptor process and one reply, so a thread
            # that had to wait its turn finds its backlog no dearer than
            # one frame.
            while frames[-1] is not None and len(frames) < DESCRIPTORS_BATCH:
                try:
                    frames.append(work.get_nowait())
                except queue.Empty:
                    break
            if frames[-1] is None:
                ended = True
                frames.pop()
            if not frames:
                continue
            try:
                self._observe(frames)
            except Exception as error:  # noqa: BLE001 - said aloud, survived
                self.telemetry.count("descriptorErrors", len(frames))
                print(f"descriptors failed at {frames[0][0]['atS']}s: {error!r}",
                      flush=True)

    def views(self) -> dict:
        """How each view's frames are timed (`Decoder.timing`) and where
        its grid starts, for /statz; with two views, how they stand to each
        other."""
        out = {}
        # With a lone face view the single decoder is the face's; otherwise
        # the body view's, beside any face and connector-face decoders.
        pairs = ((("face", self.decoder),) if self.face_only
                 else (("body", self.decoder), ("face", self.face_decoder),
                       ("faceView", self.face_view_decoder)))
        for name, decoder in pairs:
            if decoder is not None:
                out[name] = {"timing": decoder.timing, "epoch": decoder.epoch,
                             "url": decoder.url}
        if self.face_stream:
            out["faceViewSource"] = "connector" if self.face_view_stream else "phone"
        if self.sync is not None:
            skew = self.sync.skew_s()
            out["sync"] = {"timing": self.sync.timing,
                           "skewMs": round(skew * 1000) if skew is not None else None}
        return out

    def run(self) -> dict:
        decoder = Decoder(
            self.args.stream, self.telemetry,
            realtime=self.args.pose == "gpu", stopping=self.stopping,
            lost_after_s=getattr(self.args, "input_lost_after", 0.0) or 0.0)
        self.decoder = decoder
        timing_said: str | None = None
        if self.face_only:
            # The single stream is the face: the primary worker poses it as
            # the `face` view and emits facePose rows, with no assembler and
            # no descriptors (the motion descriptors are the body view's).
            worker = PoseWorker(self.pose, None, self.assembler_lock,
                                self.telemetry, on_row=self.capture.face_pose,
                                on_pose=self._on_face_pose, view="face",
                                stage="facePose", dropped_counter="facePoseDropped")
        else:
            worker = PoseWorker(self.pose, self.assembler, self.assembler_lock,
                                self.telemetry, on_row=self.capture.pose,
                                on_pose=self._on_pose)
        face_worker: PoseWorker | None = None
        face_thread: threading.Thread | None = None
        if self.face_stream:
            # The face view: its own decoder (waiting for the phone's track
            # rather than failing without it), its own pose worker at the
            # face cadence, no assembler and no descriptors.
            self.face_decoder = Decoder(
                self.face_stream, self.telemetry,
                realtime=self.args.pose == "gpu", stopping=self.stopping,
                wait_for_track=True, view="face")
            face_worker = PoseWorker(
                self.pose, None, self.assembler_lock, self.telemetry,
                on_row=self.capture.face_pose,
                on_pose=self._on_face_pose, view="face", stage="facePose",
                dropped_counter="facePoseDropped")
            face_thread = threading.Thread(
                target=self._face_loop, args=(self.face_decoder, face_worker),
                daemon=True)
        face_view_thread: threading.Thread | None = None
        if self.face_stream and self.face_view_stream:
            # The connector's camera as the face view: a third decoder,
            # for the inset alone (the face pose reads the phone's).
            self.face_view_decoder = Decoder(
                self.face_view_stream, self.telemetry,
                realtime=self.args.pose == "gpu", stopping=self.stopping,
                wait_for_track=True, view="faceView")
            face_view_thread = threading.Thread(
                target=self._face_view_loop, args=(self.face_view_decoder,),
                daemon=True)
        record_taps: list[tuple] = []
        if self.record is not None:
            # The record hears every view's full result - all 308
            # keypoints with their scores - beside the overlay, through the
            # same tap (live_pose.share_full_result); the worker's gap rows
            # reach it through on_row. A lone face view records the face
            # alone (its rows land in `faces/`).
            record_views = (("face",) if self.face_only
                            else (("body", "face") if face_worker is not None else ("body",)))
            for view in record_views:
                state = self.pose.view(view)
                listener = self.record.keypoint_listener(view, state)
                state.add_listener(listener)
                record_taps.append((state, listener))
        if self.overlay is not None:
            # The full result reaches the overlay before row_for narrows it;
            # the tap is per session on a process-wide GpuPose. A lone face
            # view draws its own skeleton on the one picture returned.
            if self.face_only:
                self.pose.view("face").on_full = self.overlay.offer_pose
            else:
                self.pose.on_full = self.overlay.offer_pose
                if face_worker is not None:
                    self.pose.view("face").on_full = self.overlay.offer_face_pose
            self.overlay.start()
            print(f"overlay: publishing {self.overlay.publisher.url} "
                  f"{self.overlay.snapshot()['size']}@{self.overlay.fps:g} "
                  f"{self.overlay.publisher.encoder}, {self.overlay.delay_s:.1f}s "
                  f"behind decode"
                  + (f", face inset from {self.face_view_stream or self.face_stream}"
                     if self.face_stream else "")
                  + (" (the connector's camera; the face keypoints read the phone's)"
                     if self.face_view_stream else ""),
                  flush=True)
        worker.start()
        if face_worker is not None:
            face_worker.start()
            face_thread.start()
        if face_view_thread is not None:
            face_view_thread.start()
        if self.audio is not None:
            self.audio.start()
        # Descriptors off the decode thread. Measuring a frame pair costs
        # ~25 ms of a 33 ms frame budget, and decisions arrive in bunches -
        # each pose row released frees the frames under it - so measuring
        # inline stalled the decoder for the bunch, the paced ffmpeg pipe
        # backed up, and the catch-up submitted pose frames faster than the
        # worker drains them. The queue absorbs the bunches; the decoder
        # never waits on Farneback.
        work: queue.Queue = queue.Queue(maxsize=DESCRIPTORS_QUEUE_DEPTH)
        observer = threading.Thread(target=self._observe_loop, args=(work,),
                                    daemon=True)
        observer.start()
        pending: dict[int, np.ndarray] = {}
        # The pose cadence's slots on distinct frames (cadence.FreshPicker):
        # a source slower than the grid repeats frames, and a pick that
        # lands on a repeat moves to the next frame that differs.
        fresh = FreshPicker(self.picker)
        deferred = 0
        wall_start = time.monotonic()
        last_log = wall_start
        last_frame_wall = wall_start
        last_index = -1
        width = height = None
        try:
            for index, at_s, yuv in decoder.frames():
                if self.stopping.is_set():
                    break
                if self.args.duration and at_s >= self.args.duration:
                    break
                last_frame_wall = time.monotonic()
                last_index = index
                self.stream_at_s = at_s
                if width is None:
                    width = yuv.shape[1]
                    height = yuv.shape[0] * 2 // 3
                gray = yuv[:height]
                self.telemetry.count("framesIn")
                if self.sync is not None:
                    self._clock_view(self.sync.body, decoder, at_s)
                if self.overlay is not None:
                    self.overlay.offer_frame(index, at_s, yuv)  # O(1): a reference
                    timing = (self.sync.timing if self.sync is not None
                              else decoder.timing)
                    if timing != timing_said:
                        timing_said = timing
                        self.overlay.offer_context("timing", timing_said)
                if not self.face_only:
                    # The body view's frames wait for their pose decision
                    # and their descriptors; a lone face view has neither.
                    pending[index] = gray.copy()
                    if len(pending) > PENDING_CAP:
                        pending.pop(min(pending))
                        self.telemetry.count("pendingEvicted")
                taken = fresh.take(index, yuv)
                if fresh.deferred != deferred:
                    deferred = fresh.deferred
                    self.telemetry.count("poseRepeatDeferred")
                if taken:
                    with self.telemetry.time_stage("rgb"):
                        rgb = cv2.cvtColor(
                            yuv.reshape(-1, width), cv2.COLOR_YUV2RGB_I420)
                    worker.submit(rgb, index, at_s)
                with self.assembler_lock:
                    rows = self.assembler.flush()
                for row in rows:
                    gray_row = pending.pop(row["frame"], None)
                    if gray_row is None:
                        self.telemetry.count("grayMissing")
                        continue
                    if not decoder.paced:
                        work.put((row, gray_row))
                        continue
                    on_grid = row["frame"] % FRAMES_PER_POSE == 0
                    if not descriptors_admit(row["frame"], work.qsize()):
                        # The reserve is the grid's: a 30 fps pair is lost,
                        # the 6 fps pair behind it is not.
                        self.telemetry.count(
                            "descriptorsDroppedGrid" if on_grid else "descriptorsDropped")
                        continue
                    try:
                        work.put_nowait((row, gray_row))
                    except queue.Full:
                        # Counted, not waited for: a frame whose descriptors
                        # are lost breaks one pair, a stalled decode breaks
                        # the pose cadence for everything behind it. A grid
                        # frame lost here is the queue full outright.
                        self.telemetry.count(
                            "descriptorsDroppedGrid" if on_grid else "descriptorsDropped")
                self._gauges(at_s, wall_start, work.qsize())
                now = time.monotonic()
                if now - last_log >= LOG_EVERY_S:
                    print(self.telemetry.log_line(), flush=True)
                    last_log = now
                if now - last_frame_wall > STALL_RESTART_S:
                    self.telemetry.count("stalls")
        finally:
            worker.stopping.set()
            decoder.stop()
            if face_worker is not None:
                # The face view ends with the body's: its decoder is
                # stopped (the loop sees `stopping` too) and its worker
                # released.
                face_worker.stopping.set()
                self.face_decoder.stop()
                face_thread.join(timeout=5.0)
            if face_view_thread is not None:
                self.face_view_decoder.stop()
                face_view_thread.join(timeout=5.0)
            if self.audio is not None:
                # Its ffmpeg dies with the decoder's; the thread finishes
                # the hop it is on, answers pending requests "closed" and
                # drops the samples.
                self.audio.stop()
                self.audio.join(timeout=5.0)
            for state, listener in record_taps:
                state.remove_listener(listener)
            if self.overlay is not None:
                # Before the capture closes: the recording, if any, must be
                # finalised on disk to ride the upload with the jsonl files.
                if self.face_only:
                    self.pose.view("face").on_full = None
                else:
                    self.pose.on_full = None
                    if face_worker is not None:
                        self.pose.view("face").on_full = None
                self.overlay.close()
            with self.assembler_lock:
                rows = [] if self.face_only else self.assembler.drain(last_index)
            for row in rows:
                gray_row = pending.pop(row["frame"], None)
                if gray_row is None:
                    continue
                work.put((row, gray_row))
            work.put(None)
            observer.join()
            if self.descriptors is not None:
                # The run's last frame is measured. The descriptor process
                # outlives the run, so what its worker kept for the next
                # pair (the patches warped from the frame before) is
                # dropped now, not when another run begins.
                try:
                    self.descriptors.reset()
                except Exception as error:  # noqa: BLE001 - said aloud; the next run resets again
                    print(f"descriptors: reset at the run's end failed ({error!r})",
                          flush=True)
            # Every frame is over the socket; the analysis flushes, answers
            # with its summary (its last readings may still arrive while it
            # does), and the link closes.
            last_at_s = (last_index / FPS) if last_index >= 0 else None
            analysis_summary = self.analysis.stop(last_at_s)
            if self.poster is not None:
                self.poster.close(timeout_s=self.poster.timeout_s + 1)
            summary = self.telemetry.snapshot()
            for key, value in analysis_summary.items():
                if key not in RESERVED_SUMMARY_KEYS:
                    summary[key] = value
            summary["run"] = self.run_name or None
            summary["captureDir"] = str(self.capture.directory)
            if self.overlay is not None:
                summary["overlay"] = self.overlay.snapshot()
            # With a record this ends the run in it (runs/<id>/summary.json)
            # and the summary carries the record's counts under `record`;
            # the parts stay open for the session's next run and close
            # with the lease (RecordKeeper). A run's own record (no
            # keeper: a test, the flat tools) closes here instead.
            self.capture.summary(summary)
            self.capture.close()
            if self.record is not None and self.records is None:
                summary["record"] = self.record.close(
                    {"ended": "run", **{k: v for k, v in summary.items() if k != "record"}})
            self.summary = summary
        return summary

    def flush_record(self, timeout_s: float = 10.0) -> None:
        """A SIGTERM mid-session: the record's open parts leave now."""
        self.capture.flush(timeout_s)

    def upload_capture(self, bucket: str) -> dict | None:
        """Copy this run's capture to gs://bucket/runs/<run>/, if named.

        Unnamed sessions keep the old behaviour (files stay on the instance);
        the run name is what makes the destination unambiguous.
        """
        if not self.run_name or not bucket:
            return None
        result = self.capture.upload(bucket, f"runs/{self.run_name}",
                                     self.telemetry)
        print(f"capture upload: {json.dumps(result)}", flush=True)
        return result


# The CPU driver of Cloud Run's autoscaler kept recommending an instance
# for 88 s after a session went quiet and had let go by 148 s (2026-09-02,
# scaling/recommended_instances against a 0.3% CPU minute); the drain
# outlasts that with margin. The concurrency driver would hold for ten
# minutes and is disabled on the service instead.
TEARDOWN_DRAIN_S = 180.0


class Teardown:
    """/teardown: drain until the autoscaler has forgotten us, then exit.

    On Cloud Run a container exit is instance death, and a GPU instance
    that is dead stops billing - but only if the autoscaler agrees it
    should be dead. Its metrics-based drivers recommend one instance for as
    long as their lookbacks read utilisation, and Cloud Run answers an exit
    inside that window by starting a replacement that idles, billed, until
    the window closes: ten GPU-minutes per teardown while the concurrency
    driver (ten-minute lookback) was active, and a five-minute idle
    replacement even on the CPU driver alone. The concurrency driver is
    disabled in service.yaml; this class handles the CPU driver by exiting
    only once the instance has been quiet - no session, no boot, no
    prefetch - for `drain_s`.

    `mode=now` keeps the old immediate exit for the caller that wants a
    fresh instance right away and will boot the replacement itself.
    """

    def __init__(self, busy: threading.Lock, drain_s: float = TEARDOWN_DRAIN_S,
                 clock=time.monotonic, exit_impl=os._exit, sleep=time.sleep):
        self.busy = busy
        self.drain_s = float(drain_s)
        self.clock = clock
        self.exit_impl = exit_impl
        self.sleep = sleep
        self._lock = threading.Lock()
        self._working = 0
        self._quiet_since = clock()
        self._draining = False
        self._generation = 0

    # -- what counts as busy ------------------------------------------------

    def working(self):
        """Context manager for anything that burns CPU or holds a request:
        the model-store prefetch, a boot, a /produce session."""
        teardown = self

        class _Working:
            def __enter__(self):
                with teardown._lock:
                    teardown._working += 1
                return self

            def __exit__(self, *exc):
                with teardown._lock:
                    teardown._working -= 1
                    if teardown._working == 0:
                        teardown._quiet_since = teardown.clock()

        return _Working()

    def quiet_for_s(self) -> float:
        with self._lock:
            if self._working:
                return 0.0
            return max(0.0, self.clock() - self._quiet_since)

    def is_working(self) -> bool:
        """Something that counts as busy is in progress right now
        (tee_mode.IdleExit asks on every tick)."""
        with self._lock:
            return self._working > 0

    def exit_in_s(self) -> float:
        return max(0.0, self.drain_s - self.quiet_for_s())

    # -- the request ----------------------------------------------------------

    def request(self, mode: str = "drain") -> tuple[int, dict]:
        """Decide a /teardown: (status, body).

        409 while /produce holds the session lock - the pipeline is never
        killed out from under an open stream. `now` takes the lock to the
        grave so nothing starts between the response and the exit. `drain`
        releases it: a /warmup or /produce inside the drain cancels the
        teardown and gets the still-warm pipeline instead of a cold boot.
        """
        if not self.busy.acquire(blocking=False):
            return 409, {"error": "a session is running"}
        if mode == "now":
            with self._lock:
                self._draining = False
                self._generation += 1
            threading.Thread(target=self._exit_now, daemon=True).start()
            return 200, {"status": "terminating"}
        self.busy.release()
        with self._lock:
            self._draining = True
            self._generation += 1
            generation = self._generation
        exit_in = self.exit_in_s()
        threading.Thread(target=self._watch, args=(generation,),
                         daemon=True).start()
        return 200, {"status": "draining", "exitInS": round(exit_in, 1),
                     "drainS": self.drain_s}

    def cancel(self, reason: str) -> bool:
        with self._lock:
            if not self._draining:
                return False
            self._draining = False
            self._generation += 1
        print(f"teardown: drain cancelled by {reason}", flush=True)
        return True

    def snapshot(self) -> dict:
        with self._lock:
            draining = self._draining
        return {"draining": draining,
                "exitInS": round(self.exit_in_s(), 1) if draining else None,
                "quietForS": round(self.quiet_for_s(), 1),
                "drainS": self.drain_s}

    # -- the exits ------------------------------------------------------------

    def _exit_now(self) -> None:
        self.sleep(0.5)
        print("teardown: exiting now so the instance stops billing",
              flush=True)
        self.exit_impl(0)

    def _watch(self, generation: int) -> None:
        while True:
            with self._lock:
                if self._generation != generation or not self._draining:
                    return
            remaining = self.exit_in_s()
            if remaining <= 0:
                break
            self.sleep(min(remaining, 1.0))
        # A session that started in the last instant owns the instance.
        if not self.busy.acquire(blocking=False):
            self.cancel("a session")
            return
        print(f"teardown: exiting after {self.drain_s:.0f}s quiet so the "
              f"instance stops billing", flush=True)
        self.exit_impl(0)


# How long a departed client's session may take to wind down before the
# busy lock is released anyway. The per-frame stop check answers within a
# frame; the tail is the descriptors drain and the capture upload.
CLIENT_LEFT_JOIN_S = 30.0


def pump_session(session, runner: threading.Thread, wfile, subscription,
                 telemetry: Telemetry, *, upload_result=lambda: None,
                 wait_s: float = 2.0, join_timeout_s: float = CLIENT_LEFT_JOIN_S,
                 clock=time.monotonic, log=print) -> str:
    """Stream a /produce session's telemetry to its SSE client until it ends.

    The open request is the session: the caller that holds it open is the
    one consuming the readings, and when it goes away there is nobody to
    produce for. So a client that disconnects mid-session stops the session
    - `stopping` is honoured within a frame - and the runner is joined
    before this returns, so the busy lock the caller releases afterwards
    really does mean the GPU is idle. Before this, a departed client left
    the runner producing to its duration or EOF with the lock already
    released: a zombie billing the Blackwell, and a second /produce free to
    collide with it.

    Returns "ended" when the session ran to its own end (duration, EOF or a
    stop) and the summary event was written, "client_left" otherwise.
    """
    messages, event = subscription
    started = clock()
    try:
        while runner.is_alive():
            event.wait(timeout=wait_s)
            event.clear()
            while messages:
                line = messages.popleft()
                wfile.write(f"data: {line}\n\n".encode())
            wfile.write(b": keepalive\n\n")
            wfile.flush()
        telemetry.unsubscribe(subscription)
        while messages:
            line = messages.popleft()
            wfile.write(f"data: {line}\n\n".encode())
        summary = session.summary or {}
        if session.error:
            wfile.write(
                f"data: {json.dumps({'kind': 'error', 'error': session.error})}\n\n".encode())
        final = {
            "kind": "summary",
            "run": session.run_name or None,
            "captureDir": summary.get("captureDir"),
            "upload": upload_result(),
            "counters": summary.get("counters"),
            "bootMs": summary.get("bootMs"),
        }
        wfile.write(f"data: {json.dumps(final)}\n\n".encode())
        wfile.flush()
        return "ended"
    except (BrokenPipeError, ConnectionResetError):
        telemetry.unsubscribe(subscription)
        session.stopping.set()
        runner.join(timeout=join_timeout_s)
        ran_s = clock() - started
        if runner.is_alive():
            log(f"produce: client left after {ran_s:.0f}s; session still "
                f"winding down after {join_timeout_s:.0f}s, releasing anyway",
                flush=True)
        else:
            log(f"produce: client left after {ran_s:.0f}s; session stopped",
                flush=True)
        return "client_left"


# How long POST /stop waits for the stopped session to let go of the slot
# (the pump releasing `busy` once the runner has wound down and written its
# summary) before answering, and how often it looks. A caller that is about
# to /produce again - the trainer restarting production on a camera change
# - then meets a free slot rather than a 409 and a wasted attempt; a
# wind-down that outlasts the wait is answered `stopping`, as before.
STOP_WAIT_S = 5.0
STOP_POLL_S = 0.05


def stop_session(holder: dict, busy: threading.Lock | None = None,
                 wait_s: float = STOP_WAIT_S, clock=time.monotonic,
                 sleep=time.sleep) -> tuple[int, dict]:
    """Decide a `POST /stop`: (status, body).

    The explicit end of a session, for the caller that cannot rely on its
    disconnect being seen: through Cloud Run's front end an aborted
    `/produce` client was observed not to reach the container for the
    whole remaining duration (stim-controller e2e, 2026-09-02), so the
    FemLed server says stop out loud and then waits for the lock to free
    before `/teardown`. Sets the running session's `stopping` flag; the
    pump writes the summary event and releases the lock as for any end.
    With `busy` (the slot's session lock) the answer waits up to `wait_s`
    for that release and says `stopped` once it has happened, `stopping`
    when it has not by then. 404 when nothing is running.
    """
    session = holder.get("session")
    if session is None:
        return 404, {"error": "no session is running"}
    session.stopping.set()
    body = {"status": "stopping", "run": session.run_name or None}
    if busy is not None and wait_s > 0:
        deadline = clock() + wait_s
        while True:
            if not busy.locked():
                body["status"] = "stopped"
                break
            if clock() >= deadline:
                break
            sleep(min(STOP_POLL_S, max(0.0, deadline - clock())))
    return 200, body


def serve(args, telemetry: Telemetry) -> int:
    """Cloud session mode: /healthz, /statz, /warmup, /teardown, /stop,
    /produce, and /overlay/* when the returned view is configured.

    With --tee (a Confidential Space slot, tee_mode.py) the control routes
    take the trainer's OIDC token, the signalling routes take the phone's
    capability, and /attestation, /evidence-key, /lease, /ingest/source
    (an external camera, external_source.py) and /tunnel/expect,
    /tunnel/clear (the camera's home connector, camlink_gateway.py) join.
    """
    tee = None
    if getattr(args, "tee", False):
        tee = TeeMode.from_env()
        tee.start()
        print(f"tee: serving {tee.origin} for "
              f"{', '.join(tee.config.trainer_invoker_service_accounts)}",
              flush=True)
    server = build_server(args, telemetry, tee=tee)
    # The slot's own end (tee_mode.IdleExit): started here, not in
    # build_server, so a test's server never exits the test.
    idle_exit = getattr(server, "idle_exit", None)
    if idle_exit is not None:
        idle_exit.start()
        print(f"tee: idle exit after {idle_exit.idle_s:.0f}s without a lease or a "
              f"session, {idle_exit.boot_idle_s:.0f}s for a boot never leased",
              flush=True)
    # A slot booted for one session has nothing to wait for: the GPU boot
    # starts now rather than at the trainer's first /warmup poll, and the
    # session finds the pipeline hot. Not a touch of the idle clock - the
    # boot is the slot's own doing, not a sign of interest.
    if tee is not None or getattr(args, "prewarm", False):
        if server.start_warmup():
            print("prewarm: booting the GPU pose ahead of the first /warmup", flush=True)
    install_sigterm_flush(server.current, records=getattr(server, "records", None))
    print(f"serving on :{server.server_address[1]}", flush=True)
    server.serve_forever()
    return 0


# How long a SIGTERM waits for the running session's record to leave.
SIGTERM_FLUSH_S = 10.0


def install_sigterm_flush(current: dict, flush_s: float = SIGTERM_FLUSH_S,
                          records: RecordKeeper | None = None) -> None:
    """A SIGTERM (the VM stopping, the launcher ending the container) with
    a record open: what it holds leaves now, bounded, before the process
    exits 0 - the running session's record, and with `records` (the
    slot's keeper) any record a lease left open between runs. Without a
    record the exit is immediate, as before."""
    def on_sigterm(*_) -> None:
        session = current.get("session")
        if session is not None and getattr(session, "record", None) is not None:
            print(f"sigterm: flushing the session's record ({flush_s:.0f}s at most)",
                  flush=True)
            try:
                session.flush_record(flush_s)
            except Exception as error:  # noqa: BLE001 - exiting anyway
                print(f"sigterm: record flush failed: {error!r}", flush=True)
        if records is not None and records.open_records():
            print(f"sigterm: flushing the lease's record ({flush_s:.0f}s at most)",
                  flush=True)
            try:
                records.close_all("flush", timeout_s=flush_s)
            except Exception as error:  # noqa: BLE001 - exiting anyway
                print(f"sigterm: record close failed: {error!r}", flush=True)
        sys.exit(0)
    signal.signal(signal.SIGTERM, on_sigterm)


# How long a lease's end (/stop, /teardown, the idle exit) waits for the
# record's last parts and summary to leave before the slot moves on.
RECORD_CLOSE_S = 25.0


def closing_exit(records: RecordKeeper, exit_impl=os._exit,
                 close_s: float = RECORD_CLOSE_S):
    """An exit that first closes what the keeper holds open, bounded: the
    teardown's and the idle exit's `exit_impl`, so a record whose lease
    ended without a /stop (an expiry, a drain) still gets its summary."""
    def exit_(code: int = 0) -> None:
        try:
            if records.open_records():
                print("exit: closing the lease's record first", flush=True)
            records.close_all("exit", timeout_s=close_s)
        except Exception as error:  # noqa: BLE001 - exiting anyway
            print(f"exit: record close failed: {error!r}", flush=True)
        exit_impl(code)
    return exit_


LEASE_BODY_CAP = 4096
EXTERNAL_VIEW_SIZE = "1280x720"


def external_view_args(session_args, external, face_source=None) -> bool:
    """Retune a /produce when its stream is the external camera's path: a
    fixed camera behind the user is landscape and not a selfie, so the view
    goes out 16:9 and unmirrored, whatever the phone's own camera is
    published as (--overlay-size/--overlay-mirror in tee/entrypoint.sh);
    and the phone's camera stays live beside it - its stream is the face
    view drawn as an inset, its microphone the one the audio stage listens
    to (Session). With `face_source` (a second ExternalSource, the
    connector's front-facing camera) attached, its path is the face view
    shown - `face_view_stream` - while `face_stream` stays the phone's for
    the keypoints and the microphone; with none attached the args are
    exactly what they were, and nothing else runs. True when it did."""
    if external is None or getattr(session_args, "stream", "") != external.stream_url:
        return False
    session_args.overlay_mirror = False
    session_args.overlay_size = EXTERNAL_VIEW_SIZE
    session_args.face_stream = external.phone_stream_url
    session_args.audio_stream = external.phone_stream_url
    if face_source is not None and face_source.active:
        session_args.face_view_stream = face_source.stream_url
    return True


def build_server(args, telemetry: Telemetry,
                 tee: TeeMode | None = None,
                 external: ExternalSource | None = None,
                 egress: Egress | None = None,
                 share: Share | None = None,
                 face_source: ExternalSource | None = None) -> ThreadingHTTPServer:
    """The session server, bound and ready for serve_forever. `tee` (built
    by serve() from the environment, or handed in by a test) switches the
    handler into TEE mode; its attestation loop is the caller's to start.
    `external` is the slot's external camera (built here in TEE mode when
    the relay is configured; a test hands in one with its network calls
    replaced); `egress` the slot's live stream (egress.py), `share` the
    phone's picture to the connector (share.py) and `face_source` the
    connector's front-facing camera (a second ExternalSource on the
    `face-ext` path, shown as the face view and never analysed), the same
    way."""
    busy = threading.Lock()
    # The session behind the busy lock, for /stop; set and cleared by the
    # /produce handler while it holds the lock.
    current: dict = {"session": None}
    # How the view is drawn for the phone (/ingest/view): `mirror`, whether
    # its picture is a mirror as the face inset; `overlay`, what is drawn
    # over the pictures (overlay.OVERLAYS: clean until the phone asks for
    # the keypoints). Kept for the slot, so it outlives the session it was
    # set in.
    view_prefs: dict = {"mirror": False, "overlay": DEFAULT_OVERLAY}
    warmup: dict = {"thread": None, "error": None}
    # The slot's open session records (record.RecordKeeper): a lease's
    # record is shared by its production runs and closed when the lease
    # ends - /stop, /teardown, the idle exit, a SIGTERM (serve()), or a
    # lease for another session. Every exit closes it first.
    records = RecordKeeper()
    exit_impl = closing_exit(records)
    teardown = Teardown(
        busy, drain_s=getattr(args, "teardown_drain_s", TEARDOWN_DRAIN_S),
        exit_impl=exit_impl)
    # TEE only: the slot exits on its own when nobody holds it (the VM then
    # stops); the caller starts it (serve()).
    idle_exit = (IdleExit(teardown, tee.lease, idle_s=tee.config.idle_exit_s,
                          boot_idle_s=tee.config.boot_idle_s, exit_impl=exit_impl)
                 if tee is not None else None)

    # Instance boot overlaps the two slowest independent costs instead of
    # paying them serially inside the first /produce: the network-bound
    # model-store prefetch and the CPU-bound torch import. Both are
    # exactly-once and re-attempted by the first boot if they fail here.
    def preboot_prefetch() -> None:
        with teardown.working():
            try:
                prefetch_model_store(telemetry)
            except Exception as error:  # noqa: BLE001 - first boot retries
                print(f"preboot: prefetch failed ({error!r}); "
                      f"the first boot retries", flush=True)

    def preboot_import() -> None:
        with teardown.working():
            try:
                import pose_track  # noqa: F401 - heavy torch import, off-path
            except Exception as error:  # noqa: BLE001 - said aloud
                print(f"preboot: import failed ({error!r})", flush=True)

    threading.Thread(target=preboot_prefetch, daemon=True).start()
    threading.Thread(target=preboot_import, daemon=True).start()

    def start_warmup() -> bool:
        """Boot the process-wide GPU pose on a thread unless it is booted or
        booting: what /warmup does, and what serve() does at once on a slot
        that exists for one session (--prewarm). Never touches the /produce
        lock; a session arriving mid-boot joins it through acquire_gpu_pose's
        lock instead of waiting cold. True when a boot was started."""
        thread = warmup["thread"]
        if _GPU_POSE["pose"] is not None or (thread is not None and thread.is_alive()):
            return False
        warmup["error"] = None

        def warm() -> None:
            with teardown.working():
                try:
                    # The descriptor process first: a moment's work, and
                    # up before the first session asks for it.
                    acquire_descriptors(telemetry)
                except Exception as error:  # noqa: BLE001 - the session starts its own
                    print(f"warmup: descriptor process not started ({error!r})",
                          flush=True)
                try:
                    acquire_gpu_pose(args, telemetry)
                except Exception as error:  # noqa: BLE001
                    warmup["error"] = repr(error)
                    print(f"warmup failed: {error!r}", flush=True)

        def warm_beats() -> None:
            # The second tagger's engines load beside the pose boot (CPU and
            # the image's disk against the GPU and the weights tmpfs), so
            # the first session does not wait for them.
            with teardown.working():
                acquire_beats_engines(args, telemetry)

        thread = threading.Thread(target=warm, daemon=True)
        warmup["thread"] = thread
        thread.start()
        if getattr(args, "audio", False) and getattr(args, "beats", False):
            threading.Thread(target=warm_beats, daemon=True, name="warm-beats").start()
        return True

    # WHEP signalling for the live overlay rides this port (relay_proxy.py);
    # nothing is served under /overlay unless a publish URL is configured.
    # The relay's loopback RTSP listener is wherever the overlay is
    # published to: that is where a relay path is read back from.
    publish = urlparse(getattr(args, "overlay_publish", "") or "")
    rtsp_base = (f"{publish.scheme}://{publish.netloc}"
                 if publish.scheme and publish.netloc else "rtsp://127.0.0.1:8554")
    relay = (RelayProxy(getattr(args, "overlay_relay_webrtc", "")
                        or "http://127.0.0.1:8889",
                        getattr(args, "overlay_relay_api", "")
                        or "http://127.0.0.1:9997",
                        public_origin=tee.origin if tee is not None else "",
                        rtsp_base=rtsp_base,
                        renditions=parse_renditions(
                            getattr(args, "overlay_renditions", "") or ""))
             if getattr(args, "overlay_publish", "") else None)
    # The external camera (external_source.py): TEE only, because the link
    # is a credential that must reach the enclave and nothing in front of
    # it. Outside TEE mode the route does not exist. Its gateway is the
    # home connector's (camlink_gateway.py, CAMLINK_GATEWAY_CONTROL).
    if external is None and tee is not None and relay is not None:
        external = ExternalSource(relay, own_ip=os.environ.get("TEE_PUBLIC_IP", ""),
                                  rtsp_base=rtsp_base,
                                  gateway=CamlinkGateway.from_env())
    if tee is None:
        external = None
    gateway = external.gateway if external is not None else None
    # The live stream (egress.py): TEE only, for the same reason as the
    # external camera - its destination is a credential (the stream key
    # rides in it) that must reach the enclave and nothing in front of it.
    # It reads the view back from the relay's overlay path and, when asked,
    # the microphone from the camera path; the HUD card (hud_card.py) is
    # what the trainer's PUT /overlay/hud fills.
    if egress is None and tee is not None and relay is not None:
        egress = Egress(
            getattr(args, "overlay_publish", "") or f"{rtsp_base}/overlay",
            f"{rtsp_base}/cam",
            own_ip=os.environ.get("TEE_PUBLIC_IP", ""),
            hud_card=HudCard(),
            encoder="nvenc" if getattr(args, "overlay_encoder", "x264") == "nvenc" else "x264",
            telemetry=telemetry)
    if tee is None:
        egress = None
    # The connector's front-facing camera (external_source.py, a second
    # instance on its own relay path): shown as the face view in place of
    # the phone's picture while attached, never analysed; its clear does
    # not take the connector with it (the body camera may be its too).
    if face_source is None and tee is not None and relay is not None:
        face_source = ExternalSource(relay, own_ip=os.environ.get("TEE_PUBLIC_IP", ""),
                                     path=FACE_EXTERNAL_PATH, rtsp_base=rtsp_base,
                                     gateway=gateway, owns_gateway=False)
    if tee is None:
        face_source = None
    # The phone's picture to the connector (share.py): TEE only, since it
    # goes through the connector's tunnel and nowhere else.
    if share is None and tee is not None and relay is not None:
        share = Share(f"{rtsp_base}/cam", gateway=gateway, telemetry=telemetry)
    if tee is None:
        share = None

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            return

        def _json(self, code: int, body: dict,
                  extra: list[tuple[str, str]] = ()) -> None:
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            for name, value in extra:
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(payload)

        # -- TEE mode --------------------------------------------------------

        def _cors(self) -> list[tuple[str, str]]:
            """The phone's cross-origin headers, in TEE mode; nothing else."""
            if tee is None:
                return []
            return cors_headers(tee.config, self.headers.get("Origin"))

        def _not_found(self) -> None:
            """404 for a route that does not exist on this slot. A small
            request body is read first: answering and closing (HTTP/1.0)
            with unread bytes in the socket makes the kernel reset the
            connection, and the client may then never see the 404."""
            length = int(self.headers.get("Content-Length") or 0)
            if 0 < length <= LEASE_BODY_CAP:
                self.rfile.read(length)
            self.send_response(404)
            self.end_headers()

        def _named_session(self, parsed) -> str | None:
            """The `session` a /stop or /teardown names (`?session=`), or
            None from a caller that names none."""
            values = parse_qs(parsed.query).get("session")
            return str(values[0]) if values and values[0] else None

        def _control_gate(self) -> bool:
            """The trainer's OIDC token on a control route in TEE mode.
            True when the request may proceed; otherwise the 401 has been
            written. Outside TEE mode the front end (Cloud Run IAM) did
            this and the answer is always True."""
            if tee is None:
                return True
            ok, reason = tee.control_auth.check(self.headers)
            if ok:
                return True
            telemetry.count("teeControlRejects")
            self._json(401, {"error": "unauthorized", "reason": reason},
                       [("WWW-Authenticate", "Bearer")])
            return False

        def _tee_public(self, parsed) -> bool:
            """/attestation and /evidence-key: what the phone reads before
            it trusts this slot with its camera. Public, CORS for the page,
            and nothing in them is secret (the token is bound to this
            slot's audience and the key is the public half)."""
            if tee is None or parsed.path not in ("/attestation", "/evidence-key"):
                return False
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return True
            if self.command != "GET":
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "GET, OPTIONS")])
                return True
            if parsed.path == "/evidence-key":
                self._json(200, tee.evidence.describe(), cors)
                return True
            nonce = parse_qs(parsed.query).get("nonce", [None])[0]
            code, body = tee.attestation_body(nonce)
            self._json(code, body, cors + [("Cache-Control", "no-store")])
            return True

        def _close_capability(self, reason: str) -> None:
            """End what the replaced capability opened: the camera leg and
            every rendition of the view on the relay, the external and
            face cameras, the share and the live stream."""
            kicked, failed = (relay.evict_all() if relay is not None else (0, []))
            for problem in failed:
                print(f"tee: evicting {problem} failed", flush=True)
            cleared = [name for name, holder in (("camera", external), ("face camera", face_source),
                                                 ("share", share), ("live stream", egress))
                       if holder is not None and holder.active and holder.clear(reason)]
            telemetry.count("teeCapabilityChanges")
            if kicked:
                telemetry.count("teeLegEvicted", kicked)
            print(f"lease: {reason}: {kicked} relay session(s) kicked"
                  f"{', cleared ' + ', '.join(cleared) if cleared else ''}", flush=True)

        def _lease(self) -> None:
            """POST /lease from the trainer: park the capability hash."""
            length = int(self.headers.get("Content-Length") or 0)
            if length > LEASE_BODY_CAP:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as error:
                self._json(400, {"error": f"invalid JSON: {error}"})
                return
            code, answer = tee.lease.grant(body)
            if code == 200:
                teardown.cancel("/lease")
                print(f"lease: session {answer['sessionId']} until "
                      f"{answer['expiresAt']}", flush=True)
                # Under another capability than the lease had: the phone
                # reloaded (its old legs are dead), or whoever else can call
                # /lease is taking the slot over. Nothing opened under the
                # old capability stays, so a takeover finds nothing of the
                # phone's to read and the phone sees its picture end.
                if tee.lease.take_replaced():
                    self._close_capability("lease under another capability")
                # Another session's record left open (a lease that ended
                # without a /stop) closes now, off this request; the same
                # session re-leasing (a trainer restart) keeps its own.
                granted = answer.get("record") or {}
                keep = ((str(granted.get("bucket") or ""), str(granted.get("prefix") or ""))
                        if granted.get("prefix") else None)
                if any((r.bucket, r.prefix) != keep for r in records.open_records()):
                    records.close_in_background("lease", keep=keep)
                # A new phone must not inherit the last one's camera; the
                # same session re-leasing (a trainer restart) keeps it.
                if (external is not None and external.active
                        and external.session_id != answer["sessionId"]):
                    external.clear("lease for another session")
                # Nor the last one's live stream: a stream is one session's.
                if (egress is not None and egress.active
                        and egress.session_id != answer["sessionId"]):
                    egress.clear("lease for another session")
                # Nor the last one's face camera, nor the picture it sent
                # to its computer.
                if (face_source is not None and face_source.active
                        and face_source.session_id != answer["sessionId"]):
                    face_source.clear("lease for another session")
                if (share is not None and share.active
                        and share.session_id != answer["sessionId"]):
                    share.clear("lease for another session")
                # Nor the last one's home connector: an expectation posted
                # for another session is dropped with it.
                if (gateway is not None and gateway.session_id
                        and gateway.session_id != answer["sessionId"]):
                    gateway.clear_quietly("lease for another session")
            else:
                telemetry.count("teeLeaseRejects")
            self._json(code, answer)

        def _tunnel(self, path: str) -> None:
            """POST /tunnel/expect and /tunnel/clear from the trainer: which
            home connector the gateway (camlink_gateway.py) accepts for the
            leased session, and dropping it. The connector's key, the
            ticket hash and the expiry go to the gateway as they came;
            none of them is logged."""
            if path == "/tunnel/clear":
                try:
                    gateway.clear()
                except GatewayError:
                    telemetry.count("tunnelGatewayUnavailable")
                    self._json(502, {"error": "gateway unavailable"})
                    return
                telemetry.count("tunnelCleared")
                print("tunnel: cleared (the trainer asked)", flush=True)
                self._json(200, {"status": "cleared"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > LEASE_BODY_CAP:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as error:
                self._json(400, {"error": f"invalid JSON: {error}"})
                return
            try:
                session_id, expectation = parse_expectation(body, tee.clock())
            except ValueError as error:
                self._json(400, {"error": str(error)})
                return
            # The lease says whose slot this is; a connector may be expected
            # for that session only (after a /teardown there is no lease
            # until the trainer leases again, and the trainer retries then;
            # a /stop between two runs leaves the lease standing).
            if session_id != (tee.lease.snapshot()["sessionId"] or ""):
                self._json(409, {"error": "lease mismatch"})
                return
            try:
                gateway.expect(expectation)
            except GatewayError:
                telemetry.count("tunnelGatewayUnavailable")
                self._json(502, {"error": "gateway unavailable"})
                return
            gateway.session_id = session_id
            telemetry.count("tunnelExpected")
            print(f"tunnel: expecting a connector for session {session_id}",
                  flush=True)
            self._json(200, {"status": "expecting"})

        def _tee_signalling_gate(self, leg: str) -> str | None:
            """The phone's capability on a WHIP/WHEP/source request in TEE
            mode. The lease's session id when it opens; None once a 401,
            400 or 413 has been written. A sealed request's body is opened
            here, whole, and `_body` hands it to the route."""
            cors = self._cors()
            self._opened_body = None
            nonce = self.headers.get("X-Masseuse-Client-Nonce") or ""
            if nonce and not CLIENT_NONCE.match(nonce):
                self._json(400, {"error": "malformed client nonce"}, cors)
                return None
            if tee.seals is None:
                capability = bearer_token(self.headers)
            else:
                seal = self.headers.get(SEAL_HEADER) or ""
                if not seal:
                    telemetry.count("teeCapabilityRejects")
                    self._json(401, {"error": "unauthorized",
                                     "reason": "the request is not sealed"},
                               cors + [("WWW-Authenticate", "Masseuse-Seal")])
                    return None
                # The IV and the tag a sealed body adds.
                length = int(self.headers.get("Content-Length") or 0)
                if length > max(relay.body_cap, LEASE_BODY_CAP) + 28:
                    self._json(413, {"error": "body too large"}, cors)
                    return None
                wire = self.rfile.read(length) if length else b""
                try:
                    opened = tee.seals.open(seal, method=self.command, target=self.path,
                                            body=wire, client_nonce=nonce)
                except SealError as error:
                    telemetry.count("teeSealRejects")
                    self._json(401, {"error": "unauthorized", "reason": str(error)},
                               cors + [("WWW-Authenticate", "Masseuse-Seal")])
                    return None
                capability = opened.capability
                self._opened_body = opened.body
            ok, info = tee.lease.check(capability)
            if not ok:
                telemetry.count("teeCapabilityRejects")
                self._json(401, {"error": "unauthorized", "reason": info},
                           cors + [("WWW-Authenticate", "Bearer")])
                return None
            return info

        def _body(self, cap: int) -> bytes | None:
            """The request's body for a route behind the gate: the one the
            gate opened from a seal, else read off the connection. None when
            it is over `cap`."""
            body = getattr(self, "_opened_body", None)
            if body is None:
                length = int(self.headers.get("Content-Length") or 0)
                if length > cap:
                    return None
                body = self.rfile.read(length) if length else b""
            return body if len(body) <= cap else None

        def _tee_answer(self, leg: str, code: int, headers, payload: bytes,
                        session_id: str, path: str | None = None,
                        ) -> tuple[int, list, bytes] | None:
            """Dress a forwarded answer for the phone: the relay's own CORS
            replaced by ours, and on a 201 the signed DTLS fingerprint. An
            answer with no fingerprint is refused (and its relay session
            closed) rather than handed over unvouched. The evidence binds
            the leg, not the relay path: a rendition's answer is vouched
            for the same way as the view's own."""
            kept = [(name, value) for name, value in headers
                    if not name.lower().startswith("access-control-")]
            kept.extend(self._cors())
            if self.command != "POST" or code != 201:
                return code, kept, payload
            location = next((value for name, value in kept
                             if name.lower() == "location"), "")
            secret = location_secret(location) or ""
            evidence = tee.evidence_for(
                role=leg, answer=payload,
                client_nonce=self.headers.get("X-Masseuse-Client-Nonce") or "",
                session_secret=secret, session_id=session_id)
            if evidence is None:
                telemetry.count("teeEvidenceMissingFingerprint")
                if secret:
                    relay.forward("DELETE", secret, {}, b"", leg=leg, path=path)
                return 502, self._cors() + [("Content-Type", "application/json")], \
                    json.dumps({"error": "answer carries no DTLS fingerprint"}).encode()
            telemetry.count("teeEvidenceIssued")
            kept.append(("X-Masseuse-Evidence", evidence))
            return code, kept, payload

        # -- the external camera ----------------------------------------------

        def _source(self) -> None:
            """/ingest/source: the camera the phone names instead of its own
            (external_source.py). PUT {url} connects - it blocks for the
            TLS probe and the relay's pull, twenty seconds at most - GET
            says which camera the session has, DELETE goes back to the
            phone's. Gated by the phone's capability like WHIP: the link
            is a credential, so it goes to the enclave and nowhere in
            front of it, and nothing about it (not the host) is logged.
            """
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.command not in ("PUT", "GET", "DELETE"):
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "OPTIONS, PUT, GET, DELETE")])
                return
            session_id = self._tee_signalling_gate("source")
            if session_id is None:
                return
            if self.command == "GET":
                self._json(200, external.status(),
                           cors + [("Cache-Control", "no-store")])
                return
            if self.command == "DELETE":
                had = external.clear("the phone asked")
                if had:
                    telemetry.count("externalSourceRemoved")
                body = dict(external.status())
                body["status"] = "removed" if had else "none"
                self._json(200, body, cors)
                return
            raw = self._body(LEASE_BODY_CAP)
            if raw is None:
                self._json(413, {"status": "failed", "reason": "bad-url",
                                 "error": "body too large"}, cors)
                return
            try:
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as error:
                self._json(400, {"status": "failed", "reason": "bad-url",
                                 "error": f"invalid JSON: {error}"}, cors)
                return
            try:
                answer = external.connect(body.get("url"), session_id)
            except SourceError as error:
                telemetry.count("externalSourceFailed")
                print(f"external camera: not connected ({error.reason}) for "
                      f"session {session_id}", flush=True)
                self._json(error.status, error.body(), cors)
                return
            except Exception as error:  # noqa: BLE001 - never the link itself
                telemetry.count("externalSourceFailed")
                print(f"external camera: failed ({type(error).__name__}) for "
                      f"session {session_id}", flush=True)
                self._json(500, {"status": "failed", "reason": "internal",
                                 "error": "the slot could not attach the camera"},
                           cors)
                return
            telemetry.count("externalSourceConnected")
            self._json(200, answer, cors)

        def _view(self) -> None:
            """/ingest/view: how the view is drawn for the phone. `mirror`:
            how its own picture is drawn while an external camera is the
            session's - the face inset's (the phone says whether its
            camera faces the user, so the inset reads as a mirror the way
            its own preview did). `overlay`: what is drawn over the
            pictures (overlay.OVERLAYS) - `clean`, the picture alone, the
            default; `keypoints`, the skeleton and points on both views.
            PUT {mirror?, overlay?} (at least one) sets them for the
            running session and the next; GET reads them back. Gated by
            the phone's capability like WHIP: the picture is the phone's
            to arrange.
            """
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.command not in ("PUT", "GET"):
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "OPTIONS, PUT, GET")])
                return
            if self._tee_signalling_gate("view") is None:
                return
            if self.command == "PUT":
                raw = self._body(LEASE_BODY_CAP)
                if raw is None:
                    self._json(413, {"error": "body too large"}, cors)
                    return
                try:
                    body = json.loads(raw or b"{}")
                    if not isinstance(body, dict):
                        raise ValueError("expected an object")
                    given = {k: body[k] for k in ("mirror", "overlay") if k in body}
                    if not given:
                        raise ValueError(
                            "expected {\"mirror\": true|false} and/or "
                            f"{{\"overlay\": {'|'.join(OVERLAYS)}}}")
                    if "mirror" in given and not isinstance(given["mirror"], bool):
                        raise ValueError("mirror must be true or false")
                    if "overlay" in given:
                        if not isinstance(given["overlay"], str):
                            raise ValueError(f"overlay must be one of {'|'.join(OVERLAYS)}")
                        given["overlay"] = parse_overlay(given["overlay"])
                except ValueError as error:
                    self._json(400, {"error": f"invalid body: {error}"}, cors)
                    return
                session = current["session"]
                overlay = getattr(session, "overlay", None) if session else None
                if "mirror" in given:
                    view_prefs["mirror"] = given["mirror"]
                    set_mirror = getattr(overlay, "set_mirror", None)
                    if callable(set_mirror):
                        set_mirror(given["mirror"])
                    telemetry.count("viewMirrorSet")
                if "overlay" in given:
                    view_prefs["overlay"] = given["overlay"]
                    set_overlay = getattr(overlay, "set_overlay", None)
                    if callable(set_overlay):
                        set_overlay(given["overlay"])
                    telemetry.count("viewOverlaySet")
            session = current["session"]
            overlay = getattr(session, "overlay", None) if session else None
            snapshot = overlay.snapshot() if overlay is not None else None
            self._json(200, {"mirror": view_prefs["mirror"],
                             "overlay": view_prefs["overlay"],
                             "view": (snapshot or {}).get("view")},
                       cors + [("Cache-Control", "no-store")])

        # -- the live stream --------------------------------------------------

        def _face_source(self) -> None:
            """/ingest/face-source: the connector's front-facing camera as
            the face view (external_source.py, the `face-ext` path). PUT
            {url} attaches it - the same checks as the body camera: rtsps
            only, a private host through the connector's tunnel, the leaf
            pinned; the connector's fixed link is rtsps://127.0.0.1:7443/face
            - GET says whether one is attached, DELETE puts the phone's own
            camera back. The production restarts on either, as on a body
            camera switch (the trainer sees the change in /ingest/status).
            Gated by the phone's capability like WHIP.
            """
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.command not in ("PUT", "GET", "DELETE"):
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "OPTIONS, PUT, GET, DELETE")])
                return
            session_id = self._tee_signalling_gate("face-source")
            if session_id is None:
                return
            if self.command == "GET":
                self._json(200, face_source.status(),
                           cors + [("Cache-Control", "no-store")])
                return
            if self.command == "DELETE":
                had = face_source.clear("the phone asked")
                if had:
                    telemetry.count("faceSourceRemoved")
                body = dict(face_source.status())
                body["status"] = "removed" if had else "none"
                self._json(200, body, cors)
                return
            raw = self._body(LEASE_BODY_CAP)
            if raw is None:
                self._json(413, {"status": "failed", "reason": "bad-url",
                                 "error": "body too large"}, cors)
                return
            try:
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as error:
                self._json(400, {"status": "failed", "reason": "bad-url",
                                 "error": f"invalid JSON: {error}"}, cors)
                return
            try:
                answer = face_source.connect(body.get("url"), session_id)
            except SourceError as error:
                telemetry.count("faceSourceFailed")
                print(f"face camera: not connected ({error.reason}) for "
                      f"session {session_id}", flush=True)
                self._json(error.status, error.body(), cors)
                return
            except Exception as error:  # noqa: BLE001 - never the link itself
                telemetry.count("faceSourceFailed")
                print(f"face camera: failed ({type(error).__name__}) for "
                      f"session {session_id}", flush=True)
                self._json(500, {"status": "failed", "reason": "internal",
                                 "error": "the slot could not attach the camera"},
                           cors)
                return
            telemetry.count("faceSourceConnected")
            self._json(200, answer, cors)

        def _share(self) -> None:
            """/ingest/share: the phone's picture to the connector on the
            person's computer (share.py). PUT starts it (the connector
            must be attached, and must have been asked for it there), GET
            says whether it is on, DELETE stops it. Gated by the phone's
            capability like WHIP: the picture is the phone's to send.
            """
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.command not in ("PUT", "GET", "DELETE"):
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "OPTIONS, PUT, GET, DELETE")])
                return
            session_id = self._tee_signalling_gate("share")
            if session_id is None:
                return
            if self.command == "GET":
                self._json(200, share.status(), cors + [("Cache-Control", "no-store")])
                return
            if self.command == "DELETE":
                had = share.clear("the phone asked")
                body = dict(share.status())
                body["status"] = "removed" if had else "none"
                self._json(200, body, cors)
                return
            self._body(LEASE_BODY_CAP)
            try:
                answer = share.connect(session_id)
            except ShareError as error:
                telemetry.count("shareRefusedStart")
                print(f"share: not started ({error.reason}) for session {session_id}",
                      flush=True)
                self._json(error.status, error.body(), cors)
                return
            except Exception as error:  # noqa: BLE001
                telemetry.count("shareFailed")
                print(f"share: failed ({type(error).__name__}) for session {session_id}",
                      flush=True)
                self._json(500, {"status": "failed", "reason": "internal",
                                 "error": "the slot could not start sending the picture"},
                           cors)
                return
            self._json(200, answer, cors)

        def _egress(self) -> None:
            """/ingest/egress: the live stream the phone opens (egress.py).
            PUT {url, audio?, hud?} starts it to the rtmp:// or rtmps://
            destination named, GET says whether one is on (and to which
            host, never more), DELETE stops it. Gated by the phone's capability like
            WHIP: the destination carries the stream key, so it goes to
            the enclave and nowhere in front of it, and nothing about it
            beyond the host is logged.
            """
            cors = self._cors()
            if self.command == "OPTIONS":
                self.send_response(204)
                for name, value in cors:
                    self.send_header(name, value)
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.command not in ("PUT", "GET", "DELETE"):
                self._json(405, {"error": "method not allowed"},
                           cors + [("Allow", "OPTIONS, PUT, GET, DELETE")])
                return
            session_id = self._tee_signalling_gate("egress")
            if session_id is None:
                return
            if self.command == "GET":
                self._json(200, egress.status(), cors + [("Cache-Control", "no-store")])
                return
            if self.command == "DELETE":
                had = egress.clear("the phone asked")
                body = dict(egress.status())
                body["status"] = "removed" if had else "none"
                self._json(200, body, cors)
                return
            raw = self._body(LEASE_BODY_CAP)
            if raw is None:
                self._json(413, {"status": "failed", "reason": "bad-url",
                                 "error": "body too large"}, cors)
                return
            try:
                body = json.loads(raw or b"{}")
                if not isinstance(body, dict):
                    raise ValueError("not an object")
            except ValueError as error:
                self._json(400, {"status": "failed", "reason": "bad-url",
                                 "error": f"invalid JSON: {error}"}, cors)
                return
            try:
                answer = egress.connect(body, session_id)
            except EgressError as error:
                telemetry.count("egressRefused")
                print(f"egress: not started ({error.reason}) for session "
                      f"{session_id}", flush=True)
                self._json(error.status, error.body(), cors)
                return
            except Exception as error:  # noqa: BLE001 - never the destination itself
                telemetry.count("egressFailed")
                print(f"egress: failed ({type(error).__name__}) for session "
                      f"{session_id}", flush=True)
                self._json(500, {"status": "failed", "reason": "internal",
                                 "error": "the slot could not start the stream"},
                           cors)
                return
            self._json(200, answer, cors)

        def _egress_stop(self) -> None:
            """POST /egress/stop from the trainer: cut the live stream (its
            kill switch for the fans' layer). The trainer may stop a
            stream, never start one or name where it goes."""
            if self.command != "POST":
                self._json(405, {"error": "method not allowed"}, [("Allow", "POST")])
                return
            if not self._control_gate():
                return
            length = int(self.headers.get("Content-Length") or 0)
            if 0 < length <= LEASE_BODY_CAP:
                self.rfile.read(length)
            had = egress.clear("the trainer asked")
            if had:
                telemetry.count("egressStoppedByTrainer")
            self._json(200, {"status": "stopped" if had else "none", **egress.status()})

        def _hud(self) -> None:
            """PUT /overlay/hud from the trainer: the HUD card's state for
            the live stream (hud_card.py), drawn into the stream and
            nowhere else. The words are the trainer's; the card bounds
            them and draws what it is given."""
            if self.command != "PUT":
                self._json(405, {"error": "method not allowed"}, [("Allow", "PUT")])
                return
            if not self._control_gate():
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > LEASE_BODY_CAP:
                self._json(413, {"error": "body too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
                state = egress.set_hud_state(body)
            except ValueError as error:
                self._json(400, {"error": f"invalid body: {error}"})
                return
            telemetry.count("hudCardUpdates")
            self._json(200, {"status": "ok", "tiles": len(state["tiles"]),
                             "egress": egress.status()["active"]})

        # -- the relay routes ------------------------------------------------

        def _overlay(self) -> bool:
            """Serve /overlay/* and /ingest/* if that is what this is; True
            when handled.

            Short and lock-free: these never take the /produce lock or a
            teardown hold - a subscriber's signalling must not keep an
            idle instance alive, and must not wait behind a session.

            The overlay leg needs a publishing session; the ingest leg (a
            phone's camera arriving over WHIP at the relay's `cam` path)
            deliberately does not: the trainer that owns this slot
            publishes the camera first and starts the session that reads
            it once /ingest/status shows the track. /ingest/source (the
            external camera) is the same shape with the relay pulling
            instead of the phone pushing; it exists in TEE mode only.
            """
            parsed = urlparse(self.path)
            matched = relay_route(parsed.path)
            if matched is None:
                return False
            if relay is None:
                self._json(404, {"error": "overlay is not configured"})
                return True
            # `path` is the relay path a WHEP request names: the view's
            # own (`overlay`) or a rendition's (`overlay-half`, ...); the
            # leg, the gate and the evidence are the same for all of them.
            kind, secret, path = matched
            if kind == "source":
                if external is None:
                    self._json(404, {"error": "an external camera needs a "
                                              "Confidential Space slot"})
                else:
                    self._source()
                return True
            if kind == "view":
                if tee is None:
                    self._json(404, {"error": "the face inset needs a "
                                              "Confidential Space slot"})
                else:
                    self._view()
                return True
            if kind == "face-source":
                if face_source is None:
                    self._json(404, {"error": "a front-facing camera from the "
                                              "computer needs a Confidential Space slot"})
                else:
                    self._face_source()
                return True
            if kind == "share":
                if share is None:
                    self._json(404, {"error": "sending the phone's picture to the "
                                              "computer needs a Confidential Space slot"})
                else:
                    self._share()
                return True
            if kind in ("egress", "egress-stop", "hud"):
                if egress is None:
                    self._json(404, {"error": "a live stream needs a "
                                              "Confidential Space slot"})
                elif kind == "egress":
                    self._egress()
                elif kind == "egress-stop":
                    self._egress_stop()
                else:
                    self._hud()
                return True
            if kind in ("status", "ingest-status"):
                if self.command != "GET":
                    self.send_response(405)
                    self.send_header("Allow", "GET")
                    self.end_headers()
                    return True
                if not self._control_gate():
                    return True
                code, body = (relay.status(current["session"])
                              if kind == "status"
                              else relay.ingest_status(external, egress, view_prefs,
                                                       share=share, face_source=face_source))
                self._json(code, body)
                return True
            leg = "whip" if kind == "whip" else "whep"
            session_id = ""
            if tee is not None:
                # The phone's preflight is ours to answer: the relay never
                # sees a request the capability has not opened.
                if self.command == "OPTIONS":
                    self.send_response(204)
                    for name, value in self._cors():
                        self.send_header(name, value)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return True
                session_id = self._tee_signalling_gate(leg)
                if session_id is None:
                    return True
            if (leg == "whep" and current["session"] is None
                    and self.command != "OPTIONS"):
                self._json(503, {"error": "no session is running",
                                 "whep": "/overlay/whep",
                                 "renditions": relay.rendition_paths()}, self._cors())
                return True
            if tee is not None and self.command == "POST" and secret is None:
                # One publisher and one subscriber per lease. Only the
                # lease's holder gets this far, so whatever holds the leg is
                # its own earlier session (a reload, a network change) and
                # is kicked rather than left to lock it out until the
                # relay's timeout. Per relay path: a phone moving to
                # another rendition keeps the one it has until it hangs up.
                try:
                    kicked = relay.evict(leg, path)
                except Exception as error:  # noqa: BLE001 - said aloud
                    print(f"tee: evicting the {leg} leg failed: {error!r}",
                          flush=True)
                    kicked = 0
                if kicked:
                    telemetry.count("teeLegEvicted", kicked)
            body = self._body(relay.body_cap)
            if body is None:
                self._json(413, {"error": "body too large"}, self._cors())
                return True
            code, headers, payload = relay.forward(
                self.command, secret, self.headers, body,
                client=self.client_address[0], leg=leg, path=path)
            if tee is not None:
                code, headers, payload = self._tee_answer(
                    leg, code, headers, payload, session_id, path)
            self.send_response(code)
            for name, value in headers:
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            if payload:
                self.wfile.write(payload)
            return True

        def do_OPTIONS(self):
            if self._tee_public(urlparse(self.path)):
                return
            if not self._overlay():
                self.send_response(404)
                self.end_headers()

        def do_PATCH(self):
            if not self._overlay():
                self.send_response(404)
                self.end_headers()

        def do_DELETE(self):
            if not self._overlay():
                self.send_response(404)
                self.end_headers()

        def do_PUT(self):
            # WHEP: GET, HEAD and PUT on the endpoint are 405, not 501.
            if not self._overlay():
                self.send_response(404)
                self.end_headers()

        def do_HEAD(self):
            if not self._overlay():
                self.send_response(404)
                self.end_headers()

        def do_POST(self):
            if self._overlay():
                return
            parsed = urlparse(self.path)
            if self._tee_public(parsed):
                return
            if parsed.path == "/lease":
                if tee is None:
                    self._not_found()
                    return
                if self._control_gate():
                    self._lease()
                return
            if parsed.path in ("/tunnel/expect", "/tunnel/clear"):
                # The home connector's gateway exists on a TEE slot only,
                # like the external camera it serves.
                if tee is None or gateway is None:
                    self._not_found()
                    return
                if self._control_gate():
                    self._tunnel(parsed.path)
                return
            if parsed.path == "/stop":
                if not self._control_gate():
                    return
                # Whose slot this is: a /stop that names another session
                # than the lease's is refused (the trainer's release of a
                # session whose slot has since been leased again; 2026-09-17
                # one such teardown cleared the next session's lease).
                if tee is not None and not tee.lease.owns(self._named_session(parsed)):
                    telemetry.count("leaseMismatch")
                    self._json(409, {"error": "lease mismatch"})
                    return
                # Answered once the slot is free again (up to STOP_WAIT_S):
                # the trainer's next /produce then lands first time.
                code, body = stop_session(current, busy)
                if code == 200:
                    print(f"stop: {body}", flush=True)
                    if tee is not None:
                        # The lease stands: the trainer stops a run to start
                        # another under the same session (a camera change),
                        # and the session's record is the lease's, not the
                        # run's. Nothing works under the lease until that
                        # /produce, and the idle clock runs from here; a
                        # /teardown, the lease's expiry, another session's
                        # lease or the idle exit is what closes the record.
                        tee.lease.note_stop()
                payload = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(payload)
                self.wfile.flush()
                return
            if parsed.path != "/teardown":
                self.send_response(404)
                self.end_headers()
                return
            if not self._control_gate():
                return
            if tee is not None and not tee.lease.owns(self._named_session(parsed)):
                # Another session's slot now (its lease came after the
                # caller's release began): its teardown is not this one's
                # to make.
                telemetry.count("leaseMismatch")
                self._json(409, {"error": "lease mismatch"})
                return
            mode = parse_qs(parsed.query).get("mode", ["drain"])[0]
            if mode not in ("drain", "now"):
                self.send_response(400)
                self.end_headers()
                self.wfile.write(b"mode must be drain or now\n")
                return
            code, body = teardown.request(mode)
            if code == 200:
                print(f"teardown: {body}", flush=True)
                if tee is not None:
                    tee.lease.clear()
                # The lease's record closes with it, off this request; the
                # exit that follows (closing_exit) waits for the close.
                if records.open_records():
                    records.close_in_background("teardown")
                if external is not None:
                    external.clear("teardown")
                if face_source is not None:
                    face_source.clear("teardown")
                if egress is not None:
                    egress.clear("teardown")
                if share is not None:
                    share.clear("teardown")
                if gateway is not None:
                    # The slot is ending: the connector is dropped so it is
                    # free for the next one (a no-op if the camera's clear
                    # above already did it).
                    gateway.clear_quietly("teardown")
            payload = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
            self.wfile.flush()

        def do_GET(self):
            if self._overlay():
                return
            parsed = urlparse(self.path)
            if self._tee_public(parsed):
                return
            if parsed.path == "/healthz":
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"ok\n")
                return
            if parsed.path in ("/statz", "/warmup", "/produce"):
                if not self._control_gate():
                    return
            if parsed.path == "/statz":
                snapshot = telemetry.snapshot()
                snapshot["teardown"] = teardown.snapshot()
                session = current["session"]
                overlay = getattr(session, "overlay", None) if session else None
                snapshot["overlay"] = (overlay.snapshot()
                                       if overlay is not None else None)
                views = getattr(session, "views", None) if session else None
                snapshot["views"] = views() if callable(views) else None
                # The live stream: on or off, its host, its restarts; never the address.
                snapshot["egress"] = egress.status() if egress is not None else None
                # The phone's picture to the connector, and the connector's
                # front-facing camera: on or off, since when.
                snapshot["share"] = share.status() if share is not None else None
                snapshot["faceSource"] = (face_source.status()
                                          if face_source is not None else None)
                # The lease's record, open between runs or not: its prefix
                # is the trainer's opaque ids, never a person.
                snapshot["records"] = [
                    {"prefix": r.prefix, "runs": len(r.runs),
                     "rows": sum(int(s.get("rows", 0)) for s in r.snapshot()["streams"].values()),
                     "upload": r.uploader.snapshot()}
                    for r in records.open_records()]
                if tee is not None:
                    snapshot["tee"] = tee.snapshot()
                    snapshot["tee"]["idleExit"] = idle_exit.snapshot()
                    snapshot["tee"]["externalCamera"] = (
                        external.status() if external is not None else None)
                body = json.dumps(snapshot).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path == "/warmup":
                # The wake-up call: load weights into VRAM before the
                # session needs them (start_warmup above; on a slot that
                # booted for this session it is already under way).
                teardown.cancel("/warmup")
                if idle_exit is not None:
                    idle_exit.touch()
                start_warmup()
                status = ("ready" if _GPU_POSE["pose"] is not None
                          else "failed" if warmup["error"] else "warming")
                body = json.dumps({
                    "status": status,
                    "error": warmup["error"],
                    "bootMs": telemetry.snapshot()["bootMs"],
                }).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
                return
            if parsed.path != "/produce":
                self.send_response(404)
                self.end_headers()
                return
            if not busy.acquire(blocking=False):
                self.send_response(409)
                self.end_headers()
                self.wfile.write(b"a session is already running\n")
                return
            teardown.cancel("/produce")
            working = teardown.working()
            working.__enter__()
            try:
                params = parse_qs(parsed.query)
                session_args = argparse.Namespace(**vars(args))
                session_args.stream = params.get(
                    "stream", [args.stream])[0]
                session_args.duration = float(
                    params.get("duration", [args.duration or 0])[0])
                # The live-vs-sideload comparison runs both modes against
                # the same loop on the same instance.
                session_args.pose = params.get("pose", [args.pose])[0]
                requested_track = params.get("track")
                if requested_track is None:
                    session_args.track = args.track
                else:
                    mounted = mounted_path(requested_track[0])
                    if mounted is None:
                        self.send_response(400)
                        self.end_headers()
                        self.wfile.write(
                            f"track must be a capture under {MOUNT_ROOT}\n"
                            .encode())
                        return
                    session_args.track = mounted
                session_args.pose_fps = float(params.get(
                    "pose_fps", [getattr(args, "pose_fps", None)
                                 or DEFAULT_POSE_FPS])[0])
                face_pose_fps = params.get(
                    "face_pose_fps", [getattr(args, "face_pose_fps", None)])[0]
                session_args.face_pose_fps = (
                    float(face_pose_fps) if face_pose_fps else None)
                # A named run lands its capture in gs://<bucket>/runs/<run>/
                # when the session ends; the name is a path segment there.
                session_args.run = params.get("run", [""])[0]
                if session_args.run and not RUN_NAME.match(session_args.run):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(
                        b"run must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}\n")
                    return
                # overlay_record=1 tees the view to overlay.mp4 in the
                # capture (and so into the run's bucket prefix): the offline
                # check that the drawn skeleton sits on the body (with
                # --overlay-layers keypoints; a clean view records the
                # picture alone).
                session_args.overlay_record = params.get(
                    "overlay_record",
                    ["1" if getattr(args, "overlay_record", False) else "0"]
                )[0].lower() in ("1", "true", "yes")
                if tee is not None:
                    # A TEE run leaves no production-capture evidence by
                    # design: no recording of the view, whatever was asked.
                    session_args.overlay_record = False
                    # What it does leave is the session's record, when the
                    # lease named one (tee_mode.Lease.record_for).
                    session_args.record = tee.lease.record_for()
                    # The camera views the lease named (tee_mode.Lease): a
                    # lone `["face"]` is the single stream posed as the face.
                    session_args.views = tee.lease.views_for()
                    # The readings go out signed with the evidence key.
                    session_args.reading_signer = tee.evidence
                    tee.lease.note_run()
                if external_view_args(session_args, external, face_source):
                    session_args.face_mirror = view_prefs["mirror"]
                # What the view draws over the pictures is the phone's
                # standing choice (/ingest/view), whatever the layout.
                session_args.overlay_layers = view_prefs["overlay"]
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.end_headers()
                # Something on the wire at once, and a comment every few
                # seconds while Session() waits on a cold boot: a silent
                # stream is what the client and the front end give up on.
                keepalive = BootKeepalive(self.wfile)
                keepalive.hello(
                    "ready" if session_args.pose == "sideload"
                    else gpu_pose_state())
                keepalive.start()
                subscription = telemetry.subscribe()
                try:
                    session = Session(session_args, telemetry, records=records)
                except Exception as error:  # noqa: BLE001 - said aloud
                    keepalive.stop()
                    # The 200 and headers are already gone; a boot crash must
                    # arrive as an event, not as a silently empty stream.
                    self.wfile.write(
                        f"data: {json.dumps({'kind': 'error', 'error': repr(error)})}\n\n".encode())
                    self.wfile.flush()
                    telemetry.unsubscribe(subscription)
                    raise
                keepalive.stop()
                if keepalive.failed:
                    # The pump's first write meets the same broken pipe and
                    # winds the session down the usual way; say why here.
                    print("produce: client left during the boot", flush=True)
                current["session"] = session

                upload: dict = {"result": None}

                def run_then_upload() -> None:
                    # The upload rides the session thread, not the request:
                    # a client that dropped mid-session still gets its rows
                    # into the bucket when the session winds down.
                    try:
                        session.run()
                    except Exception as error:  # noqa: BLE001 - said aloud
                        session.error = f"{type(error).__name__}: {error}"
                        print(f"produce: session ended early: {session.error}",
                              flush=True)
                    finally:
                        upload["result"] = session.upload_capture(
                            getattr(args, "capture_bucket", ""))

                runner = threading.Thread(target=run_then_upload, daemon=True)
                runner.start()
                # Holds the request open for the session and, if the client
                # leaves first, stops the session and waits for it - so the
                # lock released below never frees a GPU that is still busy.
                pump_session(session, runner, self.wfile, subscription,
                             telemetry,
                             upload_result=lambda: upload["result"])
            except (BrokenPipeError, ConnectionResetError):
                pass
            finally:
                current["session"] = None
                working.__exit__(None, None, None)
                busy.release()
                # A run that outlived its lease (a /stop answered
                # `stopping`, an expiry mid-session): the record is
                # nobody's now and closes, off this handler's tail.
                if tee is not None and not tee.lease.active() and records.open_records():
                    records.close_in_background("stop")

    # TEE: loopback only. The container shares the VM's network namespace,
    # so a wildcard bind would put the plain-HTTP control routes on the
    # VM's address; Caddy on :443 is the only way in (the firewall says the
    # same, this is the belt to its braces).
    server = ThreadingHTTPServer(("127.0.0.1" if tee is not None else "0.0.0.0", args.port), Handler)
    # For tests and /statz: the live session, whatever thread holds it.
    server.current = current  # type: ignore[attr-defined]
    # TEE: the watchdog serve() starts (None outside TEE mode).
    server.idle_exit = idle_exit  # type: ignore[attr-defined]
    # The /teardown state machine, for tests: its `exit_impl` is the
    # process exit a test must intercept (a `mode=now` teardown would
    # otherwise take the test runner down with it, quietly, exit code 0).
    server.teardown = teardown  # type: ignore[attr-defined]
    # TEE: the external camera and its home connector's gateway, for tests
    # and /statz.
    server.external = external  # type: ignore[attr-defined]
    server.gateway = gateway  # type: ignore[attr-defined]
    # TEE: the live stream, for tests and /statz.
    server.egress = egress  # type: ignore[attr-defined]
    # TEE: the phone's picture to the connector and the connector's
    # front-facing camera, for tests and /statz.
    server.share = share  # type: ignore[attr-defined]
    server.face_source = face_source  # type: ignore[attr-defined]
    # The GPU boot, for serve() to start ahead of the first /warmup.
    server.start_warmup = start_warmup  # type: ignore[attr-defined]
    # The slot's open session records, for serve()'s SIGTERM flush, tests
    # and /statz.
    server.records = records  # type: ignore[attr-defined]
    return server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stream", default="")
    parser.add_argument("--pose", choices=("gpu", "sideload"),
                        default="gpu")
    parser.add_argument("--pose-fps", type=float, default=DEFAULT_POSE_FPS,
                        help="pose cadence of the body view, any rate up to "
                             "the 30 fps grid's (CadencePicker: 9 is slots "
                             "0, 3, 7, 10, ...); the bridge widens with it")
    parser.add_argument("--face-pose-fps", type=float, default=None,
                        help="pose cadence of the face view (--face-stream); "
                             "default the body's")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--track", default="",
                        help="for --pose sideload: a fetched production "
                             "capture (its directory, or its poses.jsonl) "
                             "whose rows stand in for the GPU")
    parser.add_argument("--analysis-socket",
                        default=os.environ.get("ANALYSIS_SOCKET", ""),
                        help="Unix socket of the analysis process "
                             "(analysis/protocol.md); empty = run the pixel "
                             "path alone, post nothing")
    parser.add_argument("--sink-dir", default="/tmp/producer-capture")
    parser.add_argument("--run", default="",
                        help="name this session's capture; it lands in "
                             "<sink-dir>/<run> and, with --capture-bucket, "
                             "in gs://<bucket>/runs/<run>/ when the session "
                             "ends. /produce takes the same as run=")
    parser.add_argument("--capture-bucket",
                        default=os.environ.get("POSE_PREFETCH_BUCKET", ""),
                        help="GCS bucket named runs upload to; defaults to "
                             "the model-store bucket")
    parser.add_argument("--post-url", default="")
    parser.add_argument("--post-interval-s", type=float, default=1.0,
                        help="reading cadence the analysis is asked for")
    parser.add_argument("--face-frame-interval-s", type=float, default=0.0,
                        help="ask the analysis for `face` frames after the "
                             "face view's rows at most this often, sent to "
                             "the post URL's /face route for the user's "
                             "display (analysis/protocol.md); 0 = none")
    parser.add_argument("--audio", action="store_true",
                        help="also read the stream's audio track "
                             "(workload/audio): classify it into non-speech "
                             "vocalization labels with level and pitch and "
                             "send those numbers over the analysis socket; "
                             "needs CED_LIBRARY_PATH and CED_MODEL_PATH")
    parser.add_argument("--views",
                        type=lambda s: [v.strip() for v in s.split(",") if v.strip()],
                        default=None,
                        help="the camera views this session reads, comma-separated "
                             "(body, face); a lone 'face' analyses the single "
                             "--stream as the face view (the slot takes it from "
                             "the lease). Default: the body view, as before")
    parser.add_argument("--face-stream", default="",
                        help="a second stream, decoded beside --stream and "
                             "drawn as an inset over the view (with its own "
                             "keypoints when they are on): the phone's camera while "
                             "--stream is a fixed camera behind the user. In "
                             "TEE mode it is set for a /produce on the "
                             "external camera's path. Needs --pose gpu")
    parser.add_argument("--audio-stream", default="",
                        help="the stream whose audio track --audio reads; "
                             "default --stream's (the phone's, in TEE mode, "
                             "when both cameras are present)")
    parser.add_argument("--beats", action="store_true",
                        help="with --audio, also run the second AudioSet "
                             "tagger (workload/audio/beats.py) every "
                             "--beats-hop-s of audio over each of the "
                             "trailing --beats-windows-s and send its class "
                             "scores and the window's embedding (`beats` "
                             "messages, one per window); needs torch and "
                             "BEATS_MODEL_PATH")
    parser.add_argument("--beats-windows-s", "--beats-window-s", dest="beats_windows_s",
                        type=parse_beats_windows, default=TAGGER_WINDOWS_S,
                        help="the second tagger's trailing windows, seconds, "
                             "comma-separated (default 2,3), one engine "
                             "each, tagged in this order; the first is the "
                             "one hello's beatsWindowS names")
    parser.add_argument("--beats-hop-s", type=float, default=1.0,
                        help="one window of each length every this many "
                             "seconds of audio")
    parser.add_argument("--beats-device", default="cpu",
                        help="cpu, or cuda (each window's network as a "
                             "captured graph)")
    parser.add_argument("--beats-threads", type=int, default=4,
                        help="the CPU path's torch threads (process-wide; "
                             "0 = torch's default)")
    parser.add_argument("--duration", type=float, default=0.0)
    parser.add_argument("--input-lost-after", type=float, default=0.0,
                        help="end the session once the stream has delivered "
                             "no frames for this many seconds (a camera that "
                             "left the relay and did not come back); 0 = "
                             "keep reconnecting for the whole duration")
    # The live view returned to the phone (overlay.py, relay_proxy.py). Off
    # unless a publish URL is given; then every session publishes the
    # picture to the relay - the full Sapiens2 result painted on the frame
    # it was detected on when the phone asks for the keypoints - and
    # /overlay/whep on this port signals WebRTC subscribers to it.
    parser.add_argument("--overlay-publish", default="",
                        help="RTSP URL the view is published to "
                             "(the relay sidecar's overlay path, e.g. "
                             "rtsp://127.0.0.1:8554/overlay); empty = off")
    parser.add_argument("--overlay-size", default="1280x720",
                        help="view size, WxH, even")
    parser.add_argument("--overlay-fps", type=float, default=30.0,
                        help="view cadence; frames are duplicated "
                             "or skipped to hold it. 30 shows every frame "
                             "of the 30 fps grid; 15 every other one; a "
                             "rate that does not divide 30 steps unevenly")
    parser.add_argument("--overlay-delay-s", type=float, default=1.0,
                        help="how far behind the decode the view runs, so "
                             "each frame is drawn with the pose detected on "
                             "it (pose latency + one pose interval)")
    parser.add_argument("--overlay-mirror", action="store_true",
                        help="publish the view as a selfie: picture and "
                             "skeleton flipped left-to-right, so a phone "
                             "showing its own camera mirrored can switch to "
                             "it seamlessly")
    parser.add_argument("--overlay-layers", choices=OVERLAYS, default=DEFAULT_OVERLAY,
                        help="what the view draws over the picture to begin "
                             "with: clean (nothing: the picture alone, the "
                             "default) or keypoints (the Sapiens2 skeleton "
                             "and points on both views); the phone changes "
                             "it live through PUT /ingest/view")
    parser.add_argument("--overlay-encoder", choices=("x264", "nvenc", "auto"),
                        default="x264",
                        help="H.264 encoder: x264 ultrafast (default, needs "
                             "nothing from the driver), nvenc, or auto "
                             "(nvenc if a probe succeeds)")
    parser.add_argument("--overlay-bitrate", default="6M",
                        help="the view's H.264 bit rate (CBR, a "
                             "one-second buffer): 6M at 30 fps is the same "
                             "200 kbit per frame 3M was at 15 fps, so a "
                             "frame's quality holds as the cadence doubles")
    parser.add_argument("--overlay-record", action="store_true",
                        help="also write the view to overlay.mp4 "
                             "in the capture directory (uploaded with the "
                             "run). /produce takes overlay_record=1")
    parser.add_argument("--overlay-renditions", default="hi",
                        help="which encodings of the view the one encoder "
                             "publishes, comma-separated from hi (the "
                             "canvas at --overlay-fps and --overlay-bitrate, "
                             "relay path overlay), half (canvas at 15 fps, "
                             "3M, overlay-half), small (0.75x at 15 fps, "
                             "1700k, overlay-small) and lean (0.75x at 15 "
                             "fps, 850k, overlay-lean); a phone that cannot "
                             "keep up steps down that list. hi is always "
                             "published and the one recorded")
    parser.add_argument("--overlay-relay-webrtc",
                        default="http://127.0.0.1:8889",
                        help="the relay's WHEP endpoint, loopback")
    parser.add_argument("--overlay-relay-api",
                        default="http://127.0.0.1:9997",
                        help="the relay's control API, loopback")
    parser.add_argument("--serve", action="store_true")
    parser.add_argument("--tee", action="store_true",
                        help="Confidential Space slot (tee_mode.py): the "
                             "trainer's OIDC token gates the control routes, "
                             "the phone's capability gates WHIP/WHEP, every "
                             "answer carries attestation-bound evidence, and "
                             "no capture leaves the enclave. Needs "
                             "TEE_PUBLIC_HOST and "
                             "TRAINER_INVOKER_SERVICE_ACCOUNT; implies --serve "
                             "and --prewarm")
    parser.add_argument("--prewarm", action="store_true",
                        help="boot the GPU pose as soon as the server is up "
                             "instead of at the first /warmup (an instance "
                             "that exists for one session)")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--teardown-drain-s", type=float,
                        default=TEARDOWN_DRAIN_S,
                        help="how long the instance must have been quiet "
                             "before a /teardown exits: long enough for the "
                             "autoscaler's CPU driver to stop recommending "
                             "an instance (measured gone by 148 s), so the "
                             "exit is not answered with a replacement "
                             "instance. /teardown?mode=now skips it")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    telemetry = Telemetry()
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    if args.tee:
        # The enclave's invariants, enforced here as well as in the image's
        # baked arguments: nothing a session records may leave it.
        if args.capture_bucket:
            raise SystemExit("--tee forbids --capture-bucket: a TEE run "
                             "uploads no capture")
        if args.overlay_record:
            raise SystemExit("--tee forbids --overlay-record")
        args.serve = True
    if args.serve:
        return serve(args, telemetry)
    if not args.stream:
        raise SystemExit("--stream is required outside --serve")
    if args.run and not RUN_NAME.match(args.run):
        raise SystemExit("--run must match [A-Za-z0-9][A-Za-z0-9._-]{0,63}")
    session = Session(args, telemetry)
    summary = session.run()
    upload = session.upload_capture(args.capture_bucket)
    print(json.dumps({
        "bootMs": summary["bootMs"],
        "counters": summary["counters"],
        "gauges": summary["gauges"],
        "analysis": summary.get("analysis"),
        "run": summary["run"],
        "captureDir": summary["captureDir"],
        "upload": upload,
    }, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
