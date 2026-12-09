# masseuse-video-tee

The confidential-computing enclave that camera streams are analysed in,
published so that anyone can read what happens to their video and check
that the machine they are connected to is running exactly this.

The camera is a device's own, a network camera behind the person that the
device names, or, through the open-source connector
[masseuse-camlink](https://github.com/Masseuse-ai/masseuse-camlink) running on
the computer in the room, that computer's own camera and microphone or a
camera on the home network. Whichever it is, the video is decrypted in two
places only: on the person's own devices and inside a Google Cloud
Confidential Space VM (`a3-highgpu-1g`: Intel TDX, one H100 in
confidential-computing mode). This repository is that VM's infrastructure,
the container image it runs, and the tools to verify both. The operator's
fleet runs in the dedicated project `prod-masseuse-video-tee` and serves
masseuse.ai and the services that lease its slots; the same released image
can boot in any other project ("Who it serves").

## What happens to your video and audio

Inside the enclave, in code that is in this repository:

- The stream is decoded into frames.
- A person detector (RT-DETRv4) finds the person in each frame.
- A keypoint detector (Sapiens2-1B) estimates body keypoints on the person.
- Regional motion descriptors are computed from the pixels around a few
  keypoint-anchored regions (optical-flow statistics: how much, how fast, in
  which direction a region moves).
- The view is streamed back to the same device that sent the video, and
  to nothing else unless the user opens a live stream (below, "The live
  stream"): then the same view, with a HUD card drawn over it and with the
  microphone when asked, also goes to the one streaming destination the
  user named from their device. The view is the picture: nothing is drawn
  on it - no boxes, no status lines - unless the user asks for the
  keypoints (`PUT /ingest/view {overlay: "keypoints"}`, the device's
  capability), when the skeleton and points are drawn on the frame they
  were detected on, and taken off again the same way; a user who runs the
  picture through their own tools gets the picture. It is encoded in four
  renditions at once, from the one picture:
  the full view at 30 fps, the full view at 15 fps, and three quarters of
  its size at 15 fps at two bit rates. They give things up in that order -
  frame rate first, then resolution, then bits - and the device picks one
  and moves between them, stepping down when it drops frames and back up
  when it stops; which rendition it watches changes nothing about what is
  analysed.
- A device that cannot keep up also sends its own camera at fewer frames
  a second (never at a lower resolution or bit rate). The frames it sends
  are laid on a fixed 30 fps grid with repeats where it sent none, and the
  keypoint detector's picks skip a repeat of the frame it last posed for
  the next frame that differs, so it keeps working from distinct, sharp
  pictures at any upload rate down to ten a second.
- With a second camera - a fixed one behind the user, through a connector
  or named directly (the trust boundary below) - the phone's own camera
  stays live too. The fixed camera's picture is the session's: the body
  view, which everything above runs on. The phone's picture is decoded
  beside it, its person and keypoints found by the same detectors at the
  same cadence, and drawn as an inset in the top-right corner of the view
  (with its keypoints when they are on), cropped to follow the face and
  mirrored the way the phone's own preview was when its camera faces the
  user (the phone says which, `PUT /ingest/view`). When the person has
  chosen a front-facing camera in their connector (OBS's virtual camera
  working on the phone's own picture, say; the trust boundary below), that
  camera's stream is decoded in place of the phone's for the inset alone,
  fitted whole and drawn on by nothing; the keypoints still come from the
  phone's picture, and its own camera is back as the inset the moment the
  choice is undone. The two pictures are
  lined up by the time each frame was taken - both senders time their
  frames with their own clocks (RTCP sender reports), the relay keeps
  those times, and `workload/reader/` reads them beside the frames - so
  the inset shows the same moment as the body view. Only the phone's
  microphone is listened to then, being the one near the user's face; the
  fixed camera's sound, if it has any, is not read.
- When the stream carries an audio track (the phone's microphone travels
  with its camera unless you turn it off with `?mic=0`; a network camera's
  microphone, when it has one), the audio is decoded to 16 kHz mono and,
  every half second, a two-second window is scored by the CED audio tagger
  against its 527 AudioSet sound classes: the non-speech vocalization
  labels the analysis is about (breathing, groan, gasp, sigh and the like),
  "speech" so that talk can be told apart and set aside, and the room's
  own sounds (music, a fan, rain, a machine's hum) so that a person's sound
  over a background can be told from the background. The window's level
  and pitch go with the scores, and once a second four numbers about the
  second just heard: its spectrum's centroid and flatness, the share of
  its power under 300 Hz, and its level. No speech recognition or
  transcription runs; a class score is not a word or a voice, and nothing
  identifies the voice.
- Every second, the trailing two-second and three-second windows are each
  also scored by a second AudioSet tagger, BEATs (Microsoft's, from
  microsoft/unilm), against the same 527 classes. Each pass yields a
  mean-pooled summary of its window: 768 numbers, the average of the
  model's last layer over the window, from which the window's samples and
  words cannot be recovered. Both go to the analysis module and into the
  session record, beside the first tagger's scores.
- Frames and audio are then discarded. Nothing of them is written to disk;
  the VM has no persistent storage and nobody operating it can read its
  memory.

The keypoints (the face view's included, as their own rows), descriptors
and vocalization labels, which identify nobody, go to an analysis module
that turns them into a few numbers per second for the slot's controller:
on the operator's fleet, the masseuse (the masseuse.ai service on Cloud
Run). The analysis module
runs inside the same enclave as a separate process, receives no frames and
no audio, and its logic is not published; its exact version is pinned by
hash in this repository so the attested image says which one is running.
The numbers, never frames or sound, are what leaves the enclave, over TLS to
the controller's address that is itself part of the attestation; the one
exception is the live stream the user opens, below. From v0.15.0 the
analysis module also reports, once a session and after 30 seconds of the
face in view, which of its two response detectors the masseuse should act
on; that reading is kept with the session's other numbers
(`analysis/protocol.md`, `post`).

For a signed-in session the enclave also keeps the session's record: the
keypoints of both views (all 308 the model emits, with their scores), the
motion descriptors, the vocalization scores, level and pitch, and the
analysis module's own rows, written every thirty seconds as files into one
storage bucket whose name is part of the attestation too, under a folder
the masseuse named for the account and the session. The record is the
same numbers the analysis sees, kept whole so the service can be improved
and the person can be shown their own session later; it holds no frame, no
audio sample, no name, address or voice. "Session records" below says what
is in it and how its destination is bound.

All of that is `workload/`: `pixel/` is the decode geometry, person
detection, keypoint detection and motion descriptors; `audio/` is the audio
decode, the classifier binding and the level and pitch measurements;
`producer/` is the session shell that runs them, draws the view returned
to the phone and speaks to the analysis module over a local socket; `tee/` is the container
image and its entrypoint. `analysis/protocol.md` names every field that
crosses to the analysis module and every field that comes back.

Every image is built from a tagged commit of this repository by its
release workflow (`.github/workflows/release.yml`) on GitHub Actions, with
SLSA provenance and a keyless signature, then signed with a key only that
workflow can use and stamped with its release tag and commit. The
attestation the enclave gives your device names the digest, the signature
and the stamp, so which release is running is read off the running image,
never off a list kept here. `VERIFY.md` says how to check that for the
digest and release your session attested; the digest and validation
record of each release is on its GitHub Release.

## Who it serves

Every slot has one controller: the identity its attested
`TRAINER_INVOKER_SERVICE_ACCOUNT` names, the only one its control routes
take a token from, and the address its attested `TRAINER_URL` names, the
only place its readings go. On the operator's fleet the controller is the
masseuse, which attests each slot before it leases it (`VERIFY.md`, "What
the clients check"), and through it the slots serve:

- **masseuse.ai's own sessions**: the phone, the cameras it names and the
  connector, as this document describes them.
- **Services that lease a slot for their own users.** The masseuse's
  internal lease API gives another service a slot for its user's device to
  publish to. The device fetches the slot's attestation and publishes to it
  directly, sealed under a capability only that device holds ("Sealed
  requests", below); the service and the masseuse see the capability's
  hash, never the capability or a frame. The masseuse relays the slot's
  readings to the service. Such a lease names no record, so the enclave
  keeps none of the session.
- **Anyone who boots a released image in a project of their own.** The
  image, its signature, its release stamp and its provenance are the same
  wherever it boots, and so is what identifies it. What the slot attests
  about where it runs (the project, the registry it was pulled from, its
  controller, its record bucket) is that deployment's; `VERIFY.md`, "Which
  values to verify against", says how to check them. The weights and the
  analysis bundle are released only to the slots `terraform/wif.tf` admits,
  and, once an operator approves a project, to that project's slots
  (`terraform/hosted.tf`): released, in production posture, on the same
  hardware, attesting the controller the approval names and no record
  bucket. `deploy/own-project` deploys such slots with
  `terraform/modules/slot`; `docs/OPERATIONS.md`, "Approving a project",
  is the operator's side.

Every reading a slot posts to its controller, and every face frame, carries
`X-Masseuse-Signature`: an Ed25519 signature by the evidence key the
attestation binds, over the route, the time and the body
(`tee_mode.EvidenceKey.sign_reading`; `verify_reading` is the controller's
check). The ID token beside it is the VM account's, which a host project's
owners hold too; the signature is the enclave's alone.

## Trust boundary

- Cloudflare fronts `masseuse.ai` (HTML/JS, session API) but never carries
  SDP, media or the media capability, only the capability's SHA-256.
- The masseuse (Cloud Run, run by masseuse.ai) orchestrates leases and
  receives the readings, and beside them the face frames for the user's
  own display (`analysis/protocol.md`, `face`: channel values, never
  keypoints). It does not proxy WHIP/WHEP for enclave slots.
  Of a live stream the user opens it learns that one is on and to which
  host, may stop it, and sends the words of the HUD card drawn into it;
  the destination itself goes from the phone to the enclave alone.
- A service that leases a slot through the masseuse learns of its sessions
  what the masseuse does: the capability's hash, the slot's origin and the
  readings relayed to it. Its user's device publishes to the slot directly,
  so the service carries no media.
- coturn is a TURN fallback the phone may use; it relays SRTP ciphertext.
- masseuse.ai itself, meaning any employee, contractor or administrator
  working on its behalf, including the owners of the Google Cloud project,
  cannot read enclave memory, SSH into the production image, redirect its
  logs, or obtain the DTLS keys or the capability.
- The owners of the enclave's Google Cloud project can do what owning it
  allows: sign an image with the launcher's key, boot it, give it the
  weights, mint a certificate for a slot's name, set the variables the
  launch policy leaves to the deployment. None of that gets them a
  session. The trainer and the camera connector hold every slot's image
  to the release workflow's public record of it (its keyless signature
  and SLSA provenance in the Sigstore transparency log, which only a run of
  `release.yml` at the tag can make) before they lease it or dial it, and
  the phone sends nothing to a slot the trainer has not vouched for that
  way. The trainer pins its connections to the TLS key the attestation
  binds before it sends its ID token, and the phone seals every request
  under its capability to a key the attestation names, so a certificate
  for the slot's name reads nothing. A released image loads only the
  weights `models.lock` names and the analysis bundle `analysis.lock`
  names, whatever the bucket holds, and a slot whose attested
  `TRAINER_INVOKER_SERVICE_ACCOUNT` names anyone besides the trainer is
  refused.
- Residual: the JavaScript bundle and the policy (which signing key and
  minimum release the clients accept) are served by masseuse.ai, and the
  phone, which cannot read the transparency log, takes the trainer's word
  for an image's provenance. The provenance on every release, this
  verifier, and the connector are the mitigations: the connector runs the
  checks itself, outside the browser, treats the served policy as
  something that can only tighten the anchors compiled into its
  reproducible build, and verifies each attested digest's signature and
  SLSA provenance against the public registry and the Sigstore
  transparency log before it sends a frame.

The external cameras keep the same boundary, with one difference the third
kind makes plain:

- **A camera the user names (RTSPS, reachable from the internet).** The phone
  hands the enclave an `rtsps://` link (`PUT /ingest/source`, sealed under
  the capability, only after the phone has verified the attestation). The
  link is a credential and stays in the enclave: the masseuse and Cloudflare learn only
  `source: external`, the enclave never logs it, nothing of it persists. The
  enclave probes the camera once for reachability and its certificate's
  SHA-256, then MediaMTX pulls RTSPS with that fingerprint pinned: trust on
  first use, from the enclave's network, so the pin is whatever answered
  that probe. Plain
  `rtsp://`, multicast, CGNAT and unspecified addresses and the VM's own
  address are refused before any connection; a private, loopback or
  link-local address is not dialed from the enclave at all but reached
  through the connector's tunnel, below.
- **A camera on the user's home network that the session names
  (masseuse-camlink, relaying).** The connector carries the camera's RTSPS
  *ciphertext* to the enclave, where `masseuse-camlink-gateway` (the second
  binary of that repository, running as one of the processes in this image)
  hands it to MediaMTX on loopback as if it were the camera. Nothing
  decrypts in between: the camera's TLS still terminates in MediaMTX with
  the certificate fingerprint pinned, so neither the connector nor the
  gateway holds the stream. The fingerprint is the one the enclave's first
  probe found, and that probe goes through the connector: the connector is
  trusted not to answer it itself and substitute a camera, as its open,
  reproducible source says it does not. Before dialing, the
  connector verifies the slot's attestation the way the phone does, against
  a policy it only lets tighten the anchors compiled into it (the signing
  key, the minimum release, this repository, the project and registry the
  slot runs from), pins the slot's TLS key to the SPKI hash in that
  attestation, and confirms in the public registry and the Sigstore
  transparency log that the attested digest is what this repository's
  release workflow signed and built at the release the image is stamped
  with. It dials only the single private-network `host:port` the session
  names. The gateway binary in this image is pinned by release tag and
  checksum (`camlink.lock`) and rebuilt from the Go module proxy by the
  image build, which refuses to build unless the bytes match the signed,
  SLSA-attested release.
- **The computer's own camera, or a home camera the connector names
  (masseuse-camlink, serving).** The connector is itself an RTSPS server,
  reachable only through its tunnel: the phone hands the enclave the fixed
  link `rtsps://127.0.0.1:7443/camera`, the enclave treats the loopback
  address as a tunnel target like any private one, probes and pins the
  connector's certificate through the tunnel as it would a camera's, and
  MediaMTX pulls the stream the same way. What the connector serves is the
  computer's camera and microphone (captured with ffmpeg, only while a
  session is reading) or a camera on the home network that it pulls itself,
  terminating that camera's TLS on the computer and pinning its certificate
  there. Here the connector is not a relay of ciphertext: it is the camera,
  and holds the picture in the clear on the person's own computer, as any
  camera program does. What holds unchanged is that the stream leaves that
  computer only inside TLS this attested image terminates, that the
  connector sends it to nothing but the slot it verified, that the enclave
  is told of the camera only by the phone's capability, and that the
  masseuse.ai service never carries a frame: it learns the connector's name
  for the camera (`POST /api/camlink/source`, so the phone can show it) and
  nothing else. That the connector does what it says is checked the way
  this image is: it is open source, and its releases are reproducible and
  signed.
- **The phone's picture to that computer, and a front-facing camera back
  (masseuse-camlink, both ways; opt-in twice).** A person who wants to
  work on their own face picture with OBS before it is shown asks for
  it on the computer (`masseuse-camlink -share-phone on`, which is the
  only thing that makes the connector accept it, and which the connector
  reports to the service) and their phone, seeing that, asks the enclave
  to send it (`PUT /ingest/share`, under the capability). One `ffmpeg`
  in this image then copies the phone's own video track off the relay's
  loopback path - no decoding, no re-encoding - and publishes it into the
  connector's `phone` path, through the gateway's own-endpoint listener
  (`127.0.0.1:7442`, every connection of which is a tunnel stream to the
  connector's own `127.0.0.1:7443`), inside TLS to the connector whose
  certificate is pinned by the SHA-256 the enclave probed through that
  same listener: the bridge that completes that TLS refuses any other
  leaf and relays nothing. So the picture leaves the enclave only inside
  the connector's own verified tunnel, to the one connector the session is
  bound to, on the computer the person is at; the connector serves it on
  that computer alone (masseuse-camlink docs/PROTOCOL.md, section 6.1).
  What the computer sends back - OBS's virtual camera, or any camera of
  its own, chosen there with `-face-camera` and served at the fixed link
  `rtsps://127.0.0.1:7443/face` - the phone hands the enclave as a second
  source (`PUT /ingest/face-source`, the same checks as the body camera:
  `rtsps://` only, a private host through the tunnel, the leaf pinned), and
  the enclave decodes it for one purpose: the face inset, shown and, when a
  live stream is on, streamed. It is never analysed. The person and face
  keypoints, the vocalizations, everything the analysis derives, come from
  the phone's own picture, which keeps publishing over WHIP as before; the
  face keypoint detector keeps reading it while the connector's picture is
  what is shown. With nothing chosen in the connector, none of this runs:
  the phone's picture is the face view by the path it always was, through
  the one decoder, with no trip through the computer.

With any of these, the phone keeps publishing its own camera to the
slot over WHIP as before, and the two pictures meet only inside this
image: the fixed camera's as the body view, the phone's (or, at the
person's asking, the connector's front-facing camera) as the face inset
drawn over it, both returned over the one WHEP leg to the same phone. The
phone's capability is what opens `PUT /ingest/view`, the one control over
how the view is drawn (its picture mirrored or not; the keypoints on or
off); the masseuse learns the layout and the inset's place from the slot's
status (`overlay.view`), what is drawn from `/ingest/status` (`view`),
whether the picture is being sent to the computer (`share`) and whether
the inset is the connector's (`faceSource`), and nothing of any picture.

**One session per slot.** A slot serves one session at a time: the lease
holds a single capability hash, and the publish and overlay routes accept
only that capability, so a second person cannot join a slot that is
someone else's. A lease under another capability (the phone reloaded, or
whoever else can call `/lease` took the slot over) ends everything the old
one opened: the camera leg and every rendition of the view are kicked off
the relay, and the fixed camera, the face camera, the picture sent to the
computer and the live stream are cleared, so nothing of the phone's is
there to read and the phone sees its picture end.

**Sealed requests.** The browser cannot see which key its TLS connection
to the slot reached, so a certificate for the slot's hostname would be
enough to read whatever crosses that connection. Nothing under the
phone's capability crosses it in the clear. The image says so in its
attested environment (`TEE_REQUEST_SEAL=v1`, which no deployment metadata
can change); the attestation document carries a P-256 seal key, made at
boot, that the evidence key vouches for; and every request under the
capability carries `X-Masseuse-Seal`: an ephemeral key of the phone's
and, under the key the two derive (ECDH, HKDF-SHA256, AES-256-GCM), the
capability, the method, the path, the time, a request id and the client
nonce, with the body (an offer, a camera's link, a stream key) sealed
beside them. The enclave opens each seal once, for the request it names,
within two minutes of its time, and refuses a bare bearer
(`workload/producer/tee_mode.py`, `SealKey`).

**The live stream (opt-in).** A user may send the view on to a
live-streaming service of their choosing, the way a creator streams a
show: the page hands the enclave the service's `rtmp://` or `rtmps://`
address, stream key included (`PUT /ingest/egress {url, audio?, hud?}`,
under the same capability as WHIP and sealed with it, after the
attestation check), and one `ffmpeg` inside the image reads the view back
from the relay's loopback path and pushes it there, with the microphone
as AAC when `audio` is asked for and, when `hud` is (the default), a HUD
card composited over the view at the bottom-left. The card's words come
from the trainer (`PUT /overlay/hud`, the trainer's identity; a few tiles
and a row for the unit), bounded and drawn as given; the producer
interprets none of them. The destination is checked the way a camera
link is: the two schemes a service's ingest speaks and no other (a web
page's `https://` is refused as `bad-scheme`), a host that resolves to a
public address and not this VM's; nothing about it beyond its host is
logged or reported, and the key stays inside the process. The transit to
the service is encrypted only when its address is `rtmps://`, and then the
service's certificate is checked against the system's roots and the
address's host name, so the key goes to the service it names; most
creator platforms publish a plain `rtmp://` ingest (OnlyFans among them,
`rtmp://cloudbetastreaming.onlyfans.com/live` in OBS's service list),
which is the service's own design for every broadcasting program and the
user's choice of destination. With the card on, the re-encode runs at
4500 kbps, or at the ceiling a service publishes for its ingest when
`PLATFORM_LIMITS` in `egress.py` names its host (OnlyFans: 2500 kbps);
with the card off the view's own encode is copied and cannot be capped.
`GET` says
whether a stream is on and to which host, `DELETE` stops it; the trainer
sees the same in `/ingest/status` (`egress`) and may stop the stream
(`POST /egress/stop`), never start one or name where it goes. The stream
lives for the lease: it survives a `/stop` (a production restarting) and
ends with the user's `DELETE`, the trainer's stop, `/teardown` and a lease
for another session. Without this, nothing of the view leaves the enclave
but the WHEP leg to the same device.

**Hardware-signed evidence.** Each session is gated on a Google Cloud
Attestation OIDC token (TDX quote + GPU report → Google-signed JWT) whose
`eat_nonce` binds the in-enclave Ed25519 evidence key and the TLS leaf's
SPKI hash. A verifier's own nonce goes after them, and the enclave refuses
one shaped like a key hash, so no token names anyone else's key beside the
enclave's. The same kind of token is exchanged at STS for the credential
the slot reads the model weights with; the VM's service account has no data
access. The project's owners can read and write the weights bucket as
owners can, and what an attested image loads from it is fixed by
`models.lock`: every file by SHA-256, the store refused when one differs.

## Session records

A session run for a signed-in account is written down, by both sides. The
masseuse writes its half (the readings it received, the device's settings
and telemetry, the conversation) and names, in the lease it grants the
slot, the folder the enclave's half goes beside:
`{account uuid}/estim_sessions/{session uuid}/enclave/` in the bucket
`TEE_CAPTURE_BUCKET` names. Both halves are files of thirty-second
windows named by the UTC second the window starts
(`part-20260915T051230Z`), so the two line up by name.

What the enclave writes (`workload/producer/record.py`):

| Stream | Content | Format |
| --- | --- | --- |
| `poses/`, `faces/` | Every keypoint-model result of the body and face views: all 308 keypoints with scores, the person box, the frame size, the flags (`dropped`, `error`, `identityUnresolved`); one row per pose step, keypoint-less rows where a step had none | Parquet (zstd), one file per window |
| `frames/` | The assembler's 21-point rows at the frame rate with the regional motion descriptors (the `frame` message of `analysis/protocol.md`) | gzipped JSONL |
| `audio/`, `segments/` | The audio stage's half-second measurements (the classifier's scores for all its classes, level, pitch, and on each whole second that second's spectral shape) and the spans the analysis asked it to type | gzipped JSONL |
| `beats/` | The second tagger's rows, two a second, one per window (two and three seconds): its scores for the 527 classes and the window's mean-pooled summary (the `beats` message of `analysis/protocol.md`) | gzipped JSONL |
| `vocal/` | The analysis module's vocalization judgements, one row each | gzipped JSONL |
| `onsets/`, `events/`, `payloads/`, `posts/` | What the analysis decided, and the readings it posted | gzipped JSONL |
| `telemetry/` | The process's counters and gauges once a second | gzipped JSONL |
| `log/` | What either process said about a failure (a link that broke and was reconnected, a message a handler could not take); empty in a session that went well | gzipped JSONL |
| `hello.json`, `summary.json` | What the record is (the lease's terms, the keypoint layout, the image's release stamp) and how it ended when the lease did, with its production runs | JSON |
| `runs/<start>/hello.json`, `runs/<start>/summary.json` | One pair per production run of the session (the trainer opens a new one when the camera changes): the two processes' `hello`/`ready`, the run's sources and views, and its summary | JSON |

Every row is stamped with the wall clock at the moment it was written. The
record has no frame, no audio sample and nothing about the person but the
numbers above; the account and session identifiers in its path are
opaque ids the masseuse minted. The layout in full (paths, the grid, each
column and row, what is not there): `docs/SESSION_RECORD.md`.

How the destination is bound:

- The bucket's name is in the attested environment (`TEE_CAPTURE_BUCKET`).
  The masseuse's policy pins it and refuses to lease a slot attesting
  another; `tee-verify` checks it (`image.env.TEE_CAPTURE_BUCKET`).
- The enclave writes as its attested identity: a Workload Identity
  Federation principal keyed to the running image digest, granted only
  `objectCreator` on that bucket. It can add a file; it cannot read, list,
  overwrite (every part is created once) or delete one. No service
  account and no person is granted a delete on the bucket, though the
  owners of its project could grant one. The parts are not signed by the
  enclave: a principal the enclave project's owners added to its identity
  pool could write parts that look the same, so a record shows what the
  enclave wrote together with the pool's audit log, not on its own.
- The prefix is validated against its shape and comes from the lease; a
  slot without a bucket refuses a lease that asks for a record, so a
  session is never silently unrecorded.
- A test run's capture (`--capture-bucket`, `runs/<name>/`) stays
  forbidden in `--tee` mode; the record is the only thing a leased
  session writes out, and only for sessions the masseuse names one for.

## Verify it yourself

`VERIFY.md` walks through it: build `verifier/` (Go), point it at a live
slot, and every claim above is checked against a token minted seconds ago
for your nonce, including the two things a browser cannot check (that the
TLS endpoint is the enclave, and the image signature), and, with
`slsa-verifier`, that the running digest is this source at the release the
image says it is. It also gives the signing key. `SECURITY.md` says how to
report a check that should hold and does not.

## What is in this repository

| Path | What |
| --- | --- |
| `workload/pixel/` | Everything that reads frames: decode geometry and stream handling (`live_pose.py`), RT-DETRv4 person detection (`vendor/rtdetrv4/`, `pose_track.py`), Sapiens2-1B keypoints (`pose_post.py`, `pose_rows.py`, `keypoints.py`), the captured CUDA graphs both forwards replay (`gpu_graph.py`) and the debug-slot bench of the pose graph over batches of crops (`pose_bench.py`), regional motion descriptors (`motion.py`), the child process the producer measures them in (`descriptor_process.py`) and its bench beside a busy producer (`descriptor_bench.py`) |
| `workload/audio/` | Everything that reads sound: the audio track decoded to 16 kHz PCM (`audio_stage.py`), the CED non-speech vocalization classifier binding (`ced.py`; the library and weights are built into the image, `Dockerfile.tee`), the second AudioSet tagger (`beats.py`; its model code and filterbank vendored under `vendor/`, the checkpoint built into the image), level and pitch (`pitch.py`, `audio_features.py`), and the debug-slot audio load bench (`audio_bench.py`) |
| `workload/producer/` | The session shell (`producer.py`), the overlay drawn back to the phone, the WHIP/WHEP relay proxy with the capability and evidence checks, the external-camera and connector ingest, the two views' clocks (`sync.py`), the enclave's boot helpers (attestation, ACME, weights and analysis bundle fetch), the socket client to the analysis module, the session record's parts and uploader (`record.py`) |
| `workload/reader/` | `stream-reader` (Go): reads a live stream's video track off the relay and hands the producer each decoded frame with the time its sender gave it, so two cameras' views line up on their senders' clocks; a frame that arrives damaged is left out, with the frames that refer to it, up to the next whole keyframe (`gate/`), never decoded with pieces missing; the frame record it writes is documented in `record/record.go` |
| `workload/tee/` | The image: `Dockerfile` (base: Python, torch, ffmpeg, `stream-reader`), `Dockerfile.tee` (MediaMTX, Caddy, the connector gateway, the launch policy), `entrypoint.sh`, `Caddyfile`, `mediamtx.tee.yml` |
| `workload/tests/` | The workload's tests, CPU only |
| `analysis/protocol.md` | What crosses the socket to the analysis module and what comes back |
| `analysis.lock` | The analysis bundle (version and SHA-256) the image will run; copied into the image |
| `models.lock` | Every weights file the image loads from the models bucket (SHA-256, size, object name); copied into the image, which refuses a store that differs, so a change to the weights is a release |
| `camlink.lock` | The `masseuse-camlink-gateway` release (tag and checksum) the image carries |
| `.github/workflows/release.yml` | The build: images to `ghcr.io` stamped with the tag and commit, SLSA provenance, keyless signature, promotion by digest into the enclave's registry, KMS signature, the GitHub Release that records the digest |
| `terraform/` | The project: service account, Workload Identity Federation pool and providers keyed to the attestation, models bucket, Artifact Registry, a subnet per region and a static IP per slot, firewall, the slot VMs spread over `slot_zones` (even slots in us-central1-a, odd in us-east5-a), the masseuse's start/stop role, the KMS signing key, the release workflow's identity, the sweeper, VPC Service Controls (off until the project has an organization) |
| `terraform/hosted.tf` | Slots hosted in approved projects: their own identity pool and provider, the bucket and registry grants, all empty until a project is approved |
| `terraform/modules/slot/` | The released slot as a module, for a project of your own: the VM, its account, addresses, firewall and the account binding its certificate needs |
| `deploy/own-project/` | A deployment of that module, with the steps (its README) |
| `verifier/` | `tee-verify`, the standalone attestation checker (`-policy-url` takes a service's published values) |
| `tools/` | `gts-acme-test.sh`: the rig that established Google Trust Services tolerates a fresh certificate on every boot |
| `build.sh` | The same two image builds, locally, without a push |
| `VERIFY.md` | How to verify a slot and the source of its image: what identifies the image (signature, release stamp, provenance), the signing key, where the release history lives |
| `docs/OPERATIONS.md` | Running it: infrastructure, build, boot, the on-demand lifecycle, signing, the sweeper, certificates |
| `docs/SESSION_RECORD.md` | The session record's layout: paths, the thirty-second grid, the Parquet and JSONL streams column by column, what is not in it |

## How it runs

A slot exists only while a session needs it. When a session needs one (a
masseuse.ai visitor taps Enable camera, or a leasing service asks for a
slot) the masseuse starts the VM (the one thing its service account
may do here); about three minutes later the enclave holds a fresh TLS
certificate from Google Trust Services issued to a key generated inside it,
the model weights are in a tmpfs, and the slot attests and takes the lease.
A minute after the session ends the enclave exits on its own and the VM is
stopped. Every boot starts from nothing: no key, certificate, weight or
frame survives it. `docs/OPERATIONS.md` has the details, timings and the
runbook.

## License

Apache-2.0 (`LICENSE`, `NOTICE`). Model weights are not in this repository;
each model's own license applies to it.
