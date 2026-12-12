# The analysis socket

The enclave runs two Python processes that matter for what happens to the
user's media:

- the **producer** (`workload/producer/producer.py`): decodes the stream,
  runs person detection and keypoint detection, computes regional motion
  descriptors, draws the view returned to the user, and, when the stream has an audio
  track, classifies it into non-speech vocalization labels with level and
  pitch, measures the spectral shape of each second, and scores it once a
  second with a second AudioSet tagger over two trailing windows
  (`workload/audio/`). Every line that reads a frame or an audio sample is
  in this repository. The descriptors are measured in a child process the
  producer starts for that alone (`workload/pixel/descriptor_process.py`,
  running `workload/pixel/motion.py`): it is given each frame's grey plane
  and four keypoints over a pipe and returns the descriptor's numbers; it
  runs as the producer's user from the producer's image, opens no socket
  and no file, keeps nothing of a run once it has ended, and ends with the
  producer.
- the **analysis** process: receives keypoints, descriptors and audio
  measurements from the producer over a local Unix socket and turns them
  into the readings the trainer consumes. Its code is not published (it is
  the operator's interpretation of those numbers), but its bytes are pinned:
  the enclave fetches the bundle named in [`analysis.lock`](../analysis.lock)
  at boot and refuses to start it unless its SHA-256 matches. The lock file
  is part of the attested image, so the attestation digest covers which
  analysis bundle ran.

The analysis process runs under its own OS user (`analysis`), starts with
nothing but the socket, has no network access of its own (everything it
emits leaves through the producer, listed below), and never receives a
frame, a crop, or an audio sample. This document is the complete list of
what crosses the socket in both directions. Anything not listed here does
not cross it.

## Transport

- One Unix stream socket, path passed to the producer as
  `--analysis-socket` (the enclave uses `/run/tee/analysis/analysis.sock`).
- The analysis process listens; the producer connects once per session and
  closes when the session ends. A connection that breaks mid-session (a
  send fails, the analysis's end closes) is not the session's end: the
  producer connects again and greets with the same `sessionId` and
  `resume: true`, and the analysis, which keeps a session whose connection
  ended without `stop` for a grace period (two minutes), carries it on
  where it was (`ready.resumed`). Nothing sent while the link was broken
  is queued; the producer counts it (`analysisDropped` in its telemetry)
  and the record's `log` stream says what happened.
- Messages are JSON objects, one per line (`\n`-terminated, UTF-8). Floats
  are carried at full precision; `NaN` may appear (Python's `json` accepts
  it) where a statistic is undefined, for example a window with no rows.
- Every message has a `kind` field. Unknown kinds are ignored by both sides
  so the protocol can grow without a flag day; the `protocol` integer in
  `hello`/`ready` names the version of this document.

## Producer to analysis

### `hello`, once, first

```json
{"kind": "hello", "protocol": 1, "fps": 30.0, "poseFps": 9.0,
 "postIntervalS": 1.0, "run": null, "sessionId": "4ce25466-...",
 "audio": true, "audioModel": "ced.cpp-abi1:ced-small-f16.gguf",
 "audioLabels": ["Speech", "Male speech, man speaking", "..."],
 "beats": true, "beatsModel": "unilm-beats:BEATs_iter3_plus_AS2M_finetuned_on_AS2M_cpt2.pt",
 "beatsClassIds": ["/m/078jl", "/m/07rjwbb", "..."], "beatsWindowS": 2.0,
 "beatsWindowsS": [2.0, 3.0], "beatsHopS": 1.0, "beatsEmbeddingSize": 768}
```

- `fps`: the decode cadence the `frame` messages arrive at.
- `poseFps`: the cadence the keypoint model runs at on the body view: the
  `pose` rows per second. It need not divide `fps`; the model's frames are
  the decode grid's slots nearest each ideal instant (at 9 of 30 fps, the
  frames 0, 3, 7, 10, 13, 17, ...: a 3-4-3 pattern of frame gaps, nine
  per thirty frames), so consecutive `pose` rows are three or four frames
  apart, not a fixed stride. A source slower than the grid arrives with
  repeated frames, and a slot that lands on a repeat of the frame last
  posed is posed on the next frame that differs instead, so a row may
  carry the frame one or two after its slot (its `frame` and `atS` are
  that frame's); a source whose picture stops changing keeps the cadence
  with repeats after one slot's wait. Rows stay in frame order either way.
- `postIntervalS`: how often the analysis is expected to emit a `post`.
- `run`: the operator's name for a captured test session, or `null` in
  production.
- `sessionId` (absent in older producers): the trainer's session id the
  slot is leased to (the record's), or the run's own id without a lease;
  an opaque string the analysis uses only as the key a `resume` names.
- `resume` (only on a reconnect, `true`): take up the session parked
  under `sessionId` if it is still there; otherwise this hello starts a
  new one, and `ready.resumed` says which happened.
- `audio`: whether the producer runs the audio stage for this session
  (`audio` messages may follow and `classify` requests are answered).
  `false` means the stream's sound is not read at all. `audioModel` names
  the classifier build and weights (`null` without the stage).
  `audioLabels` (absent in older producers) is the classifier's whole
  label table, the 527 AudioSet class names in the model's own order: the
  order the `all` vectors in `audio` and `segment` messages follow.
- `beats` (absent in older producers, then `false`): whether the second
  tagger runs (`beats` messages may follow). `beatsModel` names its code
  and checkpoint; `beatsClassIds` its 527 classes by AudioSet ontology id,
  in the order its `scores` follow (the model's own, which is not the
  classifier's); `beatsWindowsS` (absent in older producers, then
  `[beatsWindowS]`) the trailing windows it reads, in seconds, in the
  order each hop's messages follow (`[2.0, 3.0]` in the enclave: the same
  checkpoint, one engine per window); `beatsWindowS` the first of them,
  the one it read alone before; `beatsHopS` how often it reads them;
  `beatsEmbeddingSize` the length of its `embedding`. All `null` when it
  does not run.
- `views` (absent in older producers, then `["body"]`): the camera views
  the session reads. `["body"]` is one camera. `["body", "face"]` is a
  fixed camera behind the user as the body view - everything below that
  is not marked otherwise - and the user's phone, pointed at their face,
  as a second view whose keypoints arrive as `facePose`; the audio stage
  then reads the phone's track. `["face"]` is one camera read as the face:
  a single front camera (and its microphone) with no body view, so the one
  decode loop poses that stream as the face view and its keypoints arrive
  as `facePose`, not `pose`. No `pose`, `frame` or descriptor message is
  sent in a lone-face session, and a bundle that needs a body view has
  none; the face is the whole of what is read (the detectors key off it,
  and `wearer` reads it). `facePoseFps` is the face view's keypoint
  cadence (`null` with no face view): the body's unless the producer was
  started with a different one for the face, and picked from the face
  view's own decode grid the same way; in a lone-face session it is the
  one cadence the stream is posed at, and `poseFps` gives the same.
- `faceFrameIntervalS` (absent in older producers, `null` when the
  producer has nowhere to send them; then none are sent): asks for `face`
  messages (below) after the face view's rows, at most this many seconds
  of stream time apart. The enclave passes `0.1` (`0.2` up to v0.14.1).
  Only meaningful with a `face` view; a bundle from before 2026.09.25-6
  ignores it.

### `pose`, every keypoint-model result, in order

```json
{"kind": "pose", "frame": 150, "atS": 5.0,
 "keypoints": {"left_hip": [812.4, 604.1, 0.93], "...": "..."},
 "dropped": false, "error": false, "frameSize": [1280, 720]}
```

- `frame`: decode frame index; `atS`: stream time in seconds.
- `keypoints`: name to `[x, y, score]` in source pixels, or `null` when no
  person was detected, when the pose slot was dropped under load
  (`dropped: true`), or when the model failed on that frame
  (`error: true`). The keypoint names are the model's
  (`workload/pixel/keypoints.py`).
- `frameSize`: the decoded frame's `[width, height]`, so framing can be
  judged against the picture edges. Nothing else about the picture is sent.

### `facePose`, every keypoint-model result on the face view, in order

Only in a session whose `hello` listed a `face` view.

```json
{"kind": "facePose", "frame": 45, "atS": 1.5, "bodyAtS": 3.5,
 "keypoints": {"nose": [318.2, 411.7, 0.97], "...": "..."},
 "dropped": false, "error": false, "frameSize": [720, 1280],
 "people": 1, "identityUnresolved": false}
```

- `frame`, `atS`: the face view's own decode frame index and stream time;
  its timeline is not the body view's.
- `bodyAtS`: the same moment on the body view's timeline, from the two
  streams' sender clocks (`workload/producer/sync.py`), so a face row can
  be set beside the `pose` and `frame` rows around it; `null` before the
  two views are lined up. In a lone-face session (`views: ["face"]`) the
  face is the only clock, so `bodyAtS` equals the row's own `atS` and is
  never `null`.
- `keypoints`, `dropped`, `error`, `frameSize`: as in `pose`, for the face
  view's frame. The model is the same and so are the keypoint names; the
  body points of a face view are whatever of the body the phone sees. A
  face row names the face block as well: the 238 face landmarks
  (`workload/pixel/keypoints.py`, `FACE`, indices 70-307: midline,
  eyebrows, eyelids, nose, lips, ears, iris, pupil) beside the 21 body
  points, so the analysis can measure the expression; a body row names the
  body points only. From v0.14.0 a face row names every point of the
  result (indices 0-307), as the record carries it: both hands
  (`RIGHT_HAND`, `LEFT_HAND`, 21-62) and the arms' and neck's points
  (63-69) as well, so the analysis can tell how near a hand is to the face
  and how the shoulders and neck move.
- `people`, `identityUnresolved` (from v0.15.0): how many people the person
  detector found in the face view's frame, and whether, finding more than
  one, it could not tell which of them is the one the view follows, so the
  analysis can leave out a row whose face may not be that person's; `null`
  and `false` on a dropped or errored row.

Face rows carry no descriptors: the regional motion descriptors are the
body view's alone.

### `frame`, every decoded frame that has a final pose decision, in order

```json
{"kind": "frame", "frame": 151, "atS": 5.0333,
 "keypoints": {"...": "..."},
 "fast": {"...descriptor..."}, "slow": null}
```

- `keypoints`: the pose row at frame cadence: the model's row when the frame
  is on the pose grid, a linear interpolation between the two neighbouring
  rows when it is bridged, `null` when it is not
  (`workload/pixel/motion.py`, `RowAssembler`).
- `fast`: the descriptor for the pair (previous frame, this frame) at 30 fps,
  `null` when the two frames were not consecutive or either had no usable
  pelvis frame.
- `slow`: the same descriptor for the pair five frames apart, present only on
  every fifth frame. Its spacing is its own (0.167 s, the interval the
  slow statistics were defined over), not `poseFps`'s.

A descriptor (`workload/pixel/motion.py`, `MotionSample.as_json`):

| field | meaning |
| --- | --- |
| `atS` | stream time of the pair's later frame |
| `profileRange` | per candidate axial window (key such as `m035` for centre -0.35 hip widths, `p025` for +0.25): `[left, right]` peak-to-trough range of the mean axial brightness profile of the hip-region strip, by half |
| `control` | the same statistic over windows that cannot carry the signal of interest: `back...` keys for two windows on the lower back, `bed...` keys for the candidate windows measured on the control strip, the identical warp slid sideways onto the support surface beside the body |
| `axialStrain` | `[left, right]` mean axial gradient of the axial optical flow over the hip-region rows, or `null` |
| `rigid` | least-squares similarity fit of the same flow: `translation` `[lateral, axial]`, `omega`, `scale`, and `deform` `[left, right]` (RMS residual per half), or `null` |
| `controlRigid` | the same fit on the control strip's flow, or `null` |
| `halfFlow` | `[[lateral, axial], [lateral, axial]]` mean flow per half, or `null` |
| `midlineValley` | `[width, area, depth, level]` of the dark valley the brightness profile has where the two halves meet, measured along a per-session axis: half-depth width and darkness-deficit area in hip widths, depth and on-axis level as fractions of the surface brightness beside it; `null` until the axis is fitted (the first 3 s of a stream) |
| `midlineAxis` | the fitted axis the valley is measured along: `offset` (hip widths off the strip midline), `slope` (columns per row), `depth` and `spread` (its median relative depth and the scatter of the per-row floors about the line, in hip widths, on the running mean strip: the analysis ignores the valley when the axis is not credible); `null` with `midlineValley` |
| `regionAxialFlow` | mean axial optical flow over the square hip-region patch |

Units: hip widths for positions, canonical pixels per frame for flow, grey
levels for brightness. All of these are statistics over a warped region of
the frame; none of them can be inverted into an image.

### `audio`, every half second of the audio track

```json
{"kind": "audio", "atS": 13.0, "streamS": 13.13, "hopS": 0.5, "windowS": 2.0,
 "scores": {"Wail, moan": 0.0021, "Groan": 0.0007, "Breathing": 0.31, "...": "..."},
 "all": [0.0142, 0.0003, "..."],
 "pitch": {"pitchHz": 142.3, "pitchConfidence": 0.61, "voicedFramePct": 38.2,
           "loudnessDbfs": -31.4},
 "spectral": {"centroidHz": 1184.0731526407372, "flatness": 0.021374905114062,
              "lowShare": 0.15420877950668417, "rmsDbfs": -31.86203384399414},
 "frames": [[12.532, -47.2, null], [12.548, -41.9, 139.8], "..."]}
```

Sent only when the stream has an audio track (`workload/audio/audio_stage.py`).

- `atS`: end of this hop on the audio clock (seconds of audio decoded since
  the session's audio began); `streamS`: the producer's frame clock at the
  moment the message was built, so the two can be lined up. `hopS` is the
  hop's length, `windowS` the length of the trailing window the scores and
  pitch summary were computed over (2 s once that much has been heard).
- `scores`: the CED classifier's score per label, for the labels in
  `workload/audio/ced.py` (`TARGET_LABELS`: the AudioSet classes Screaming;
  Crying, sobbing; Whimper; Wail, moan; Sigh; Groan; Grunt; Breathing; Gasp;
  Pant; and Speech, the last so that a voice in the room can be told apart
  from the others). Each is a probability-like number in [0, 1].
- `all` (absent in older producers): the same classifier's score for every
  one of its 527 classes over the same window, rounded to four decimals,
  in the order of `hello.audioLabels`. The room's sounds are in it (music,
  a fan, rain, a machine's hum, a television), which is how the analysis
  tells a person's sound over a background from the background itself.
  Class scores are all it is: no class is a word, a voice or a sample.
- `pitch`: over the same window, the median fundamental frequency in Hz of
  the frames that had one (`null` if none did), the median periodicity
  confidence of those frames, the percentage of frames that had a pitch,
  and the RMS level in dBFS.
- `spectral` (absent in older producers, and on a hop that does not end
  on a whole second: every other hop): the shape and level of the second
  that ends at `atS`, [`atS` - 1, `atS`), from one Hann-windowed FFT of
  its 16,000 samples (`workload/audio/audio_features.py`,
  `second_spectral`): `centroidHz`, the power spectrum's centroid;
  `flatness`, its spectral flatness, the geometric mean of the power
  (floored at 1e-12) over its arithmetic mean, near 0 for a pure tone and
  high for noise; `lowShare`, the share of the power under 300 Hz, where a
  machine's hum sits; `rmsDbfs`, the second's RMS level. Unrounded, as
  computed; `null` where a second has nothing to measure (the shape of
  digital silence). These are not the `segment` statistics of similar
  names: the centroid here weighs the power spectrum, the `segment`'s the
  magnitude spectrum, and those are rounded.
- `frames`: the contour of the new samples, one entry per 16 ms frame
  (64 ms window): `[time on the audio clock, level in dBFS, pitch in Hz or
  null]`. Every frame is sent exactly once. A frame is about 40 bytes; a
  second of audio becomes about 60 frames.

Nothing in an `audio` message can be turned back into sound: a level and a
pitch per 16 ms is not a waveform, four statistics of a second's spectrum
are not that spectrum, and the labels are class scores.

### `beats`, every second of the audio track

```json
{"kind": "beats", "atS": 13.0, "streamS": 13.214, "lagS": 0.214, "hopS": 1.0,
 "windowS": 2.0, "computeMs": 48.3,
 "scores": [0.00121, 3.4e-06, 0.0331, "..."],
 "embedding": [0.412, -0.087, 1.203, "..."]}
```

Sent only when the stream has an audio track and `hello.beats` is true
(`workload/audio/beats.py`: BEATs, an AudioSet tagger from microsoft/unilm,
run by the audio stage on a thread of its own). One message per `hopS` of
audio and window length in `hello.beatsWindowsS`, each over the trailing
`windowS` window ending exactly at `atS`, a hop's in that order; the
stream's first windows are zero-padded on the left. Because the tagger has
its own thread, a `beats` message can arrive after the `audio` messages of
later hops, and a hop's windows are skipped rather than queued when the
tagger falls behind (the producer counts each, `beatsDropped`). The
enclave's producer reads a 3 s window beside the 2 s one (older producers
read the 2 s alone): the same model and hop, its own engine, its messages
told apart by `windowS`; the 2 s window's messages are as they were.

- `atS`: the window's end on the audio clock, a multiple of `hopS`;
  `streamS`: the producer's frame clock when the message was sent; `lagS`:
  their difference, the window's whole delay (the decode, the wait for the
  tagger, its compute; a 3 s window's includes the 2 s window's compute
  before it); `windowS`: the window's length; `computeMs`: the tagger's
  compute for this window.
- `scores`: per-window class scores, the tagger's score for each of the
  527 AudioSet classes over the window, to three significant digits (most
  classes score far under a thousandth; a fixed number of decimals would
  flatten them), in the order of `hello.beatsClassIds`. Each is a
  probability-like number in [0, 1]; no class is a word, a voice or a
  sample.
- `embedding`: 768 numbers rounded to three decimals, a mean-pooled summary
  of the window: the average, over the window's time-frequency patches, of
  the tagger's last encoder layer, of which its class scores are a linear
  read-out. The window's samples and words cannot be recovered from it.

### `segment`, in reply to `classify`

```json
{"kind": "segment", "id": 17, "fromS": 11.62, "toS": 12.31,
 "ced": {"topLabel": "Groan", "topScore": 0.412, "scores": {"...": "..."},
         "all": [0.0142, 0.0003, "..."]},
 "pitch": {"medianHz": 118.4, "p10Hz": 109.0, "p90Hz": 131.2,
           "slopeHzPerS": -14.0, "voicedFraction": 0.72, "voicedFrames": 31,
           "pitchReliable": true, "confidence": 0.7, "frames": 43},
 "loudness": {"peakDbfs": -18.2, "meanDbfs": -26.9, "rmsDbfs": -25.1},
 "spectral": {"centroidHz": 812.5, "rolloff85Hz": 1890.6,
              "flatness": 0.0731, "lowShare300": 0.2145}}
```

The same kind of measurements over one span the analysis asked about
(`workload/audio/audio_features.py`): the classifier's scores over the span
(centred in at least one second of surrounding audio, which the classifier
needs; `all` is the whole table as in `audio`, absent in older producers),
an F0 summary, a loudness summary, and four spectral shape statistics: the
centroid, the 85% rolloff, the spectral flatness of the power spectrum (0
for a pure tone, 1 for white noise) and the share of power under 300 Hz
(where a machine's hum sits; the last two absent in older producers). The
span is taken from the producer's 20 s rolling history of the
audio; a span it no longer holds, or a malformed one, is answered with
`{"kind": "segment", "id": 17, "error": "expired" | "span" | "empty" |
"busy" | "closed" | "no-audio"}` instead.

### `stop`, once, last

```json
{"kind": "stop", "atS": 187.4}
```

The producer then waits (bounded) for `summary` and closes the socket.

## Analysis to producer

### `ready`, once, in reply to `hello`

```json
{"kind": "ready", "protocol": 1, "version": "2026.09.09-1",
 "modelVersion": "analysis/v1", "resumed": false, "vocal": {"...": "..."}}
```

`version` is the bundle version from `analysis.lock`; `modelVersion` is what
the readings carry as their `modelVersion` field. `resumed` (absent in
older bundles, then `false`) is whether this connection took up a parked
session (`hello.resume`) rather than starting one. `vocal`, when present, is
the constants the `vocal` rows below are judged against (thresholds, the
labels' names, the bundle's vocal version): numbers and names, kept in the
session record's `hello.json` so a row can be read back years later. From
bundle 2026.09.25-1 it also carries `head`: the version, threshold, feature
count and type classes of the fixed classifier that judges each measured
span from the `segment` and the trailing `audio.all` tables (`null` when
the producer sent no `audioLabels`, and the classifier's top label decides
as before), and `contextGroups`, the label groups the trailing background
is read as. Bundle 2026.09.25-4 carries a newer such classifier, fitted on
a third more reviewed spans than the one before it, over the same feature
list; `head.version` tells them apart, the fields are the same.
`face`, when present (a bundle from 2026.09.18-1 on), is the same for what
the readings carry about a `face` view: the keypoint indices and thresholds
it is computed from, the names of its channels, and that part of the
bundle's version. Numbers and names, kept in `hello.json` the same way.
From 2026.09.22-1 (`face/v4`) the reading's `face` object also carries the
head's speed (`headSpeed`, `headSpeed5s`: the rigid landmarks' centroid's
step between rows, in inter-ocular distances a second, over the last
second of face rows and the last five seconds of readings), `regions` (per face region of the keypoint
definition, the mean displacement of its landmarks in the baseline's pose
from their baseline-minute positions, inter-ocular units, `dy` downward
and `dx` outward, over the last second of face rows), and a signed channel, `browOuterZ` (the outer brows'
distance from the outer canthi against the baseline, in robust units); the
`face` constants name the regions' landmarks and the speed's rule. The
fields from before are computed as before. The per-second aggregates are
read by the newest face row's clock, not the reading's: a face row's
`bodyAtS` leads the body clock the readings are posted on by several
seconds (2026.09.22-2; 2026.09.22-1 read them by the reading's clock and
posted `regions` as `null`).
`stance`, when present (a bundle from 2026.09.24-1 on), is the same for the
posture word the readings carry: the names (`prone`, `knee_chest`, `wariza`,
`seated`, `standing`, `supine`, `side`, `unknown`), the body unit, the vote
and hold windows and the thresholds each word is judged by, kept in
`hello.json` the same way. From that bundle the reading's `positioning`
object carries `stance`, `stanceConfidence` (the two-second vote's share
behind the word) and `stanceSinceS`, with `orientation` derived from the
stance for readers from before, and its `posture` object carries `stance`
and `hipRiseBu` (the hips' height above their rest line, in body units)
beside the fields from before, which are `null` while the stance is
standing, seated or wariza (no lying reference applies) and computed as
before otherwise. The word is judged from one camera's 21 body keypoints in
the body's own units and against each landmark's rest line, so the camera
may be anywhere around him. From 2026.09.25-3 (`stance/v3`) the word is
`unknown` rather than a guess while the hips' rest line is not yet
credible and the row's shape fits both a lying posture and a kneeling one
(the same keypoints from a camera behind him), and a hips' line that
would put the hips' rest above the shoulders' rest is not used until a
lying stretch corrects it; the `stance` constants name the thresholds
(`rest.hipsAboveShouldersMaxBu`, `unresolved`, `kneeChest.rearKneeFlexDeg`).
The fields are the same; only the word's timing at the start of a run and
its reading of a fold seen from below the hips change.
From 2026.09.25-5 (`stance/v4`) the rest lines learn only from rows with a
hip and a knee in frame (a body passing close to the lens with the legs
out of frame taught them where it was, not where it lies), and when the
body has been still for 30 s with the hips and shoulders both more than a
body unit off their lines, the lines are re-seeded from the still rows;
the `stance` constants name both (`rest.contactInFrame`, `rest.reanchor`).
The same bundle's reading carries `rhythmSnr` and `rateConfidence` beside
the contraction rate: the best channel's in-band to out-of-band power
ratio, and a confidence in the rate from it (0 while the channel shows no
rhythm at the contraction period, when no onsets are emitted either; 1 at
twice the gate), so a reader weighs the rate by it; both `null` before the
detector is ready. Its `posture` object carries `buckPeakedness`, the
share of the movement band's power in its strongest bin, a diagnostic
beside `buckPowerRatio`; the fields from before are computed as before.
From 2026.09.24-2 (`face/v5`) the reading's `face` object also carries
`hazard`: the analysis's probability that the response peaks within 30 and
within 60 seconds (`p30`, `p60`, their logits, and `featuresPresent`, the
share of the model's inputs the object had), read from the `face` object's
own fields alone (the indices and trend clocks, the channels, the regions,
the head's speed) by a fixed model whose identity the `face` constants name
(`hazard`: its version, horizons, column count and rule). It is `null`
while the face is not present or its baseline is not ready. The passage of
time is not in it: the analysis does not know how long a session has run,
and the reader adds that. The fields from before are computed as before.
From 2026.10.04-1 (`face/v6`) the face view's keypoints are fitted, row by
row, to a model of the head in three dimensions, and the face's measures
are read on that head as if it faced the camera: a face turned, tipped or
tilted reads as it would front-on, each measure with the head's own effect
on it taken off, and no row is set aside for its pose. The reading's `face`
object also carries `pose3d` (the head's `yawDeg`, `pitchDeg` and
`rollDeg`, its `distanceMm` from the camera and `distanceRel` against the
baseline's, and the newest row's `state`: `fitted`, `predicted` from the
head's motion for at most a second while a row cannot be fitted, or
`absent`), `eyes` (per eye, `L` and `R`, its `closure` against the
baseline, its `ratio`, whether it is `measured` and how far it is turned
from the camera, `facingDeg`; and `measuredCount`), `mouth` (`opening` and
`openingRel`, with `openingSd` and `openingCarried`, the share of the last
rows whose opening was held from earlier rows rather than seen; `jawDrop`,
`stretch`, `jawDropCoef` and `measured`), `motion3d` (`angularSpeedDegS`,
`linearSpeedMmS`, `thrashDegS`, `swayRangeDeg`, `swayReversals`,
`approachPerS`, `tremorDegS`) and `fit` (the newest row's `state`,
`residualMm`, the points `measured` per face region, `rows1s` by state,
`calibrated` and `focalScale`); the `face` constants name the head model
(`head3d.rig`: its version and SHA-256), the camera, the fit's thresholds,
the row states, the angles' senses and the pose correction. Its `hazard` is
a model fitted on readings measured this way, named in the constants as
before. The fields from before keep their names and meanings; their values
are measured on the fitted head.
From 2026.10.04-2 the `face` object also carries `headDeg` (`yaw`, `pitch`
and `roll`: the head's turn from the baseline minute's pose in degrees, from
the newest row whether fitted or predicted, at most 90 either way, in the
senses the constants' `wire.headDeg` names), so a head turned past the head
channels' thirty degrees, where they read 100, is still said for the user's
display; `null` while no face is present or before the baseline. The
display's head channels in `wire` follow the newest row too, and while that
row is predicted `wire` holds the last fitted rows' face where it was
`null`. `channels` and everything read from them, `hazard` among them, are
as before.
`events`, when present (a bundle from 2026.10.04-3 on), is the same for the
reading's `events` block (`post`, below): for each of its two detectors,
`onsetEnd` and `peak`, the model's version and SHA-256, the operating rate
it is set at, in false calls an hour, and the threshold that rate gives;
numbers and names, kept in `hello.json` the same way.
`wearer`, when present (a bundle from 2026.10.06-1 on, in a session with a
face view), is the same for the reading's `wearer` block (`post`, below):
the model's version (`wearer/v1`) and SHA-256, the seconds of the face it
reads (`faceS`, 30), how many numbers it reads them as (`columns`), and its
two cut-points on the probability it gives (`cutpoints`: `woman` at or
above, `man` at or below); numbers and names, kept in `hello.json` the same
way.

### `post`, at the post cadence

```json
{"kind": "post", "body": {"atS": 12.0, "modelVersion": "analysis/v1", "...": "..."}}
```

The reading. The producer treats `body` as opaque JSON: it appends it to the
session capture (`posts.jsonl`, or the record's `posts/` parts), emits it on
the session's event stream, and POSTs it to the trainer URL it was started
with. It carries numbers only. From bundle 2026.09.29-1 the body also
carries `warmup` once the contraction detector's front end has calibrated
on its first 45 s of descriptors: `readyAtS`, the stream instant it did,
and `onsets`, how many contractions it decoded in that span, which it holds
until its channel is final and never counts into the reading's recent
onsets; `null` before, and the count may read 0 in the reading that carries
the instant and fill in the next.
From bundle 2026.10.04-3 the body also carries `events` (`modelVersion`
`events/v1`): two detectors over the reading's per-second channels, one
that calls the start and the end of a response, the other a single peak.
`onsetEnd` is the first's state at the reading: `p`, the detector's
smoothed probability for the second; `threshold`, the operating level it
calls at; `open`, whether an event is open; `active`, whether an onset has
been called and its end not yet; `onsetAtS`, the open event's start once
it is called, and `calledAtS`, when that onset was called; `endAtS` and
`endCalledAtS`, the last event's end and when it was called. `peak` is the
second detector's: `p` and `threshold` likewise, `calledAtS` its last call
and `peakAtS` the peak's time. `calls` lists the last eight calls of both,
oldest first, each with its `kind` (`onset`, `end` or `peak`), `atS` (when
it was called), `eventAtS` (the instant it names) and `score`; the list is
repeated in every reading, so a reading superseded before it was read loses
no call. Every time is on the reading's clock (`atS`); the detectors'
constants are `ready.events` (above). From bundle 2026.10.07-1 the first
detector's onset is the first second its level reached half its height so
far, and its event closes sooner the longer it has lasted, with no fixed
length but 180 s; its `onset` and `end` calls then carry `eventId`, the
event's number, the same on an event's two calls, and the `end` call also
`onsetAtS`, the event's start as it closed. From bundle 2026.10.09-2 the
second detector reads two sets of trees and moves from the first to the
second as the stream's last ten minutes fill with speech (the classifier's
speech score); its block, its calls and its constants are as before.
From bundle 2026.10.06-1 the body also carries `wearer` (`modelVersion`
`wearer/v1`) in a session with a face view, and `null` in the others:
whether the face in view reads as a woman's or a man's, read once a session
from the face view's rows with one person in view and the identity
resolved. `faceS` counts the whole seconds of the face view's clock that
held a fitted face, up to 30; `closed` is true once those 30 seconds have
been read, and then `decided` is `woman` or `man`, or `null` when the
reading decides neither; `p` is the probability that the face reads as a
woman's, `null` while open or when the face could not be read; `decidedAtS`
is the reading's `atS` when it closed. The same values ride every reading
after, to the end of the session. The masseuse reads `decided` to choose
which of the two detectors in `events` it acts on (`onsetEnd` for a woman,
`peak` otherwise) and keeps its default while `decided` is `null`; the
block's constants are `ready.wearer` (above).
From bundle 2026.12.09-1 the body also carries `rateReadable` and
`descriptorCoverage`. The contraction detector lays each `frame`'s
descriptors at the frame's own time (`frame.atS`), so a frame whose
descriptors did not arrive leaves its place in the series empty instead
of closing it up, and it reads a rate only from a series that holds most
of its frames. `rateReadable` is `null` until the detector's front end
has had its first 45 s, then `true` while the series can be read and
`false` while it cannot: too few of the trailing frames brought their
descriptors, or the newest have stopped arriving. While it is `false` no
onset is emitted (onsets already settled stand), `rhythmSnr` is `null`,
and the rate and `rateConfidence` are 0 once the reading is
`calibrationReady` and `null` before. `descriptorCoverage` is the share,
0 to 1, of the trailing ninety seconds of frames (fewer at the start)
whose descriptors arrived, `null` until `rateReadable` is not. A rate of 0 with
`rateReadable` true is a body that is not contracting; with `rateReadable`
false it is a body the detector could not read, and a consumer says that
rather than showing a zero. From the same bundle `posture` and
`positioning` are sampled at the newest `pose` row's time, not the newest
`frame`'s; the fields from before keep their names and meanings.
From bundle 2026.12.12-1 the contraction detector follows the rhythm from
one channel of the descriptors to another: when the channel it reads has
shown no rhythm for more than ten seconds and another shows one at twice
the gate (where `rateConfidence` would read 1), it reads that channel
from then on, moving at most once a minute. `rhythmSnr` and
`rateConfidence` are of the channel it reads at the reading, and the
`gauges` count `modeSwitches` rises with each move; the fields keep their
names and meanings, and a rate of 0 means what it meant. From the same
bundle (`face/v7`) the reading's `face` object no longer carries one of
its indices, nor the two clocks that were kept for it; the fields that
remain keep their names, meanings and values, and `hazard` and the
`events` block are computed as before. And a vocalization the analysis
accepted twice, as a span of its own and again inside a longer one, is
counted once in the reading (`vocal`, below).

A lone-face session (`hello.views` is `["face"]`: a single front camera and
its microphone, with no body view) is read from the face and the audio
alone. The `face` object and its `hazard`, the `events` block's two
detectors and their `calls`, and the `wearer` block are all produced from
the `facePose` rows and the `audio`/`segment` measurements, with no `pose`,
`frame` or descriptor message to draw on. A bundle that serves this path
must time its detectors off the face view's clock (the readings are posted
on the face clock, `facePose.atS`, which is also the only clock
`facePose.bodyAtS` carries) and must not require a body-derived channel
(`positioning`/`posture`'s stance and hip numbers, the motion descriptors'
`buck*`, `rhythmSnr`): those stay `null` with no body view. What a consumer
of this path reads back is a non-null `face.hazard` (`p30`, `p60`), the
`events` `calls` (`onset`, `peak`, `end`), and the `wearer` read once the
face has been in view thirty seconds - the fields a downstream
readings-to-events consumer of the lone-face path keys on. From bundle
2026.10.16-1 a lone-face session's readings are posted after its
`facePose` rows, once a second of the face clock from its first posed
row, with `posture` and `positioning` `null`.
Besides the readings, a leased session's
record (`workload/producer/record.py`, described in the README under
"Session records") is the other path out of the enclave: the keypoints,
descriptors, audio measurements (the second tagger's `beats` rows among
them) and the analysis's rows, written to the
attested capture bucket under the prefix the trainer's lease named. Frames
and samples are on neither path.

### `face`, after a face row, at the frame cadence

Only when `hello` carried `faceFrameIntervalS`, from bundle 2026.09.25-6.

```json
{"kind": "face", "body": {"atS": 41.7, "present": true, "confidence": 0.97,
 "baselineReady": true, "channels": {"eyeBlinkL": 12.3, "jawOpen": 0.0, "...": "..."}}}
```

A frame for the user's own display: the channel values the reading's
`face` object carries (the same names, read from the same smoothed rows),
sent between readings so the display can follow the face at the face
rows' pace rather than once a second. `body.atS` is the newest face row's
clock; `present` whether a face is in view (from 2026.09.26-1, one placed
within a second of the newest row: a row dropped under load or one the
fit could not place is not the face gone; in 2026.09.25-6 it was whether
the very last row was placed); `confidence` the model's on that row;
`baselineReady` whether the first-minute baseline the channels are
measured against is in; and `channels` the twenty-seven channel values
the display reads (the contract's rig channels and five more), or `null`
before the baseline or while no face is present. From 2026.09.26-1 the
frame's unit channels are on the display's scale, 100 at a full movement
in inner-canthal units (the `face` constants' `wire.displayRange`), where
the reading's `channels` are a detector's, 100 at three robust units of
the baseline minute's own jitter; the reading's `face` object carries the
same twenty-seven on the display's scale as `wire` from that bundle, so a
reading agrees with the frames around it. The reading's own `present`
keeps its rule (the very last row placed): the `hazard` in the reading is
a model fitted on readings read that way, and its trend windows move when
a held second fills a gap (2026.09.26-1 held the reading's too, for one
roll; 2026.09.26-2 restored it). Nothing else of the reading's `face` object is
in it: no aggregate, clock, region, witness or hazard, and, like every
message on this socket, no keypoint. The producer treats `body` as opaque
JSON and sends it to the trainer alone, at the readings' URL with the last
path segment `face` in place of `readings`: it is not appended to the
capture or the record (the record's `posts` stream has the `face` object
once a second) and not emitted on the session's event stream. A frame that
is still unsent when the next arrives is replaced by it, and a frame never
displaces a reading. From 2026.10.04-2 a frame also carries `headDeg`, the
reading's (above), and its head channels are the newest row's. From
2026.10.04-5 it carries `headAbsDeg` too (`yaw`, `pitch` and `roll`: the
head as the camera sees it, the newest row's own angles against a face
square to the camera, fitted or predicted, in `headDeg`'s senses; yaw and
roll within 180, pitch within 90), from the first row in view and so
before the baseline as well, `null` while no face is present; the user's
display draws the head by it, so a head held tilted or on its side through
the baseline minute is drawn as it is. The reading's `face` object does not
carry it. And from that bundle the frame's eyes and mouth (the eyes'
openings and lids, the jaw, the lips) are the newest row's rather than the
median of the last three rows, so a blink of a row or two reaches the
display; the reading's `wire` follows the frame, and its `channels`, which
the `hazard` reads, keep the median.

### `onset`, `event`, `payload`

```json
{"kind": "onset", "atS": 12.34}
{"kind": "event", "fromS": 12.34, "toS": 13.1}
{"kind": "payload", "payload": {"...": "..."}}
```

Finer-grained records the analysis keeps alongside the readings; the
producer appends each to the capture (`onsets.jsonl`, `events.jsonl`,
`payloads.jsonl`) and emits `onset` and `payload` on the session's event
stream. Like `post`, they are numbers about the session, never media.

### `vocal`, one per judgement of the audio measurements

```json
{"kind": "vocal", "row": {"kind": "decision", "atS": 12.31, "...": "..."}}
```

The analysis's account of one step of its vocalization typing: `row.kind`
is `activation` (a classifier activation opened or closed a span),
`decision` (a span was judged, with the scores, level, pitch and duration
it was judged on and the verdict), `segment_error` (a `classify` it asked
for was not answered) or `baseline` (the reference level or pitch it
compares against changed). A `decision` from bundle 2026.09.25-1 on also
carries the head's score for the span (`headScore`), the head's version,
the type it named (`type`, beside the classifier's `topLabel`) and its
probability per type class (`typeProbs`); `rejected` joins the verdicts
(the head scored the span under its threshold and neither the type head
nor the classifier's top label called it breath; a span under the
threshold that is breath by either stays `breathing`). A `decision` from
bundle 2026.12.12-1 on also carries `repeatOf`: `null` for a sound of its
own, or, for an accepted span that shares more than half of the shorter
of the two with a sound the reading already counts, that sound's bounds
(`[startS, endS]`); such a span is judged and recorded as any other and
adds nothing to the reading's counts, and the share is named in
`ready.vocal` with the other thresholds. Everything in `row` is a
number, a label name or a timestamp, derived from the `audio` and
`segment` messages above; no sample is anywhere near it. The producer appends each row to the session
record's `vocal/` stream (`workload/producer/record.py`) and does not emit
it on the session's event stream or send it anywhere else.

### `hud`

```json
{"kind": "hud", "lines": ["...", "..."]}
```

Accepted and not drawn. The view returned to the user carries no
lettering any more (`workload/producer/overlay.py`: the picture, with the
keypoints when the user asks), so the producer takes this message and
drops it; it stays in the protocol so an analysis bundle that still sends
it needs no change, and will be removed once none does. Nothing the
analysis says reaches the picture.

### `gauges`

```json
{"kind": "gauges", "values": {"backlog": 0, "onsetsEmitted": 3}}
```

Numbers for the producer's telemetry line and `/status` snapshot.

### `log`

```json
{"kind": "log", "text": "calibrated at 41.2s"}
```

Printed by the producer to its own log and kept in the session record's
`log` stream (`docs/SESSION_RECORD.md`) with `source: analysis`: a handler
that could not take a message says so here, once per kind, and the
message's failure is that message's alone; the session goes on.

### `classify`

```json
{"kind": "classify", "id": 17, "fromS": 11.62, "toS": 12.31}
```

A request to measure one span of the audio (at most 10 s long, on the audio
clock), answered with a `segment`. This is how the analysis types a sound
it noticed in the frame contour: it names the span, the producer measures
it. The request carries two timestamps and an id; it cannot ask for
samples, and the reply never contains any.

### `summary`, once, in reply to `stop`

```json
{"kind": "summary", "summary": {"analysis": {"...": "..."}}}
```

Merged into the session summary the producer writes to the capture and
prints at exit. Keys the producer owns (`bootMs`, `counters`, `gauges`,
`stagesMs`, `run`, `captureDir`, `overlay`) are never overwritten.

## What this means for a user

Frames and audio samples exist in the producer process and nowhere else.
Between the producer and the analysis process travel keypoints (named
points in pixel coordinates), the descriptors above (per-window statistics
of brightness and optical flow in a body-carried frame), the audio
measurements above (class scores, a level and a pitch per frame, four
statistics of each second's spectrum, and the same over spans the
analysis asks about; the second tagger's class scores and its mean-pooled
summary of each of its windows, once a second), and the
analysis's own numbers
coming back. The analysis bundle can be shown to be the one the lock names
(its SHA-256 is checked before it starts, and the lock is inside the
attested image) even though its source is not published.
