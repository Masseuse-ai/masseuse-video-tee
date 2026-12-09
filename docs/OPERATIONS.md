# Operations

How the enclave project is stood up and run. `README.md` says what it is;
`VERIFY.md` how anyone checks it from outside. Everything here is the
operator's side of the same boundary: none of it grants access to what runs
inside a slot.

## Prerequisites

- `gcloud` authenticated as an owner of `prod-masseuse-video-tee`
  (`operator_members` in `terraform.tfvars`).
- Terraform >= 1.6.
- DNS for `slot-N.tee.masseuse.ai` (A records, DNS-only, and a CAA record
  pinning `tee.masseuse.ai` to Google Trust Services, `pki.goog`) is managed
  with the masseuse.ai zone, outside this repository.

## 1. Infrastructure

```sh
cd terraform
cp terraform.tfvars.example terraform.tfvars   # placeholder digest is fine for now
terraform init
terraform apply -target=google_compute_address.slot -target=google_artifact_registry_repository.images \
    -target=google_iam_workload_identity_pool_provider.attestation_prod \
    -target=google_iam_workload_identity_pool_provider.attestation_debug \
    -target=google_storage_bucket.models
terraform apply    # everything except a running VM (vm_running = false)
```

The state bucket `gs://prod-masseuse-video-tee-tf-state` was created by
hand (`versions.tf`). `terraform output slot_hosts` prints the static IP per
hostname.

**Where the slots are.** `slot_count` slots are spread over `slot_zones` by
index: with the defaults, even slots in `us-central1-a` and odd slots in
`us-east5-a` (`terraform output slot_zones`), each region with its own
subnet and static IPs (`network.tf`). A Spot stockout in one zone then
leaves the trainer the other zone's slots to start. The examples below use
`slot-0`, which is in `us-central1-a`; for an odd slot pass its zone. Adding
slots is a change to `slot_count` followed by, in order: a targeted apply of
the addresses (`-target=google_compute_address.slot`, plus
`-target=google_compute_subnetwork.tee` for a new region), the link-router
DNS apply so the new hostnames resolve before their first boot mints a
certificate, then the full apply. Each new VM boots once when created (the
provider cannot create a local-SSD VM stopped) and its boot idle exit
powers it off about five minutes later; a create refused with
`ZONE_RESOURCE_POOL_EXHAUSTED` is re-applied later.

## 2. The image

Every image is built by `.github/workflows/release.yml` from a tag:

```sh
git tag vX.Y.Z && git push origin vX.Y.Z   # through the release identity
```

A tag is final: the repository's ruleset "Tags are immutable" (every tag;
no update, deletion or force push; no bypass actor, the release identity
included) refuses to move or remove one, so a mistaken tag is answered by
the next tag. A tag whose build failed keeps its Release saying so
(`v0.2.0`).

The workflow builds the base (`workload/Dockerfile`) and the TEE layer
(`workload/tee/Dockerfile.tee`) with BuildKit, every layer zstd, one OCI
manifest per image, pushes them to `ghcr.io/masseuse-ai/masseuse-video-tee`
(and `-base`), runs the smoke test on the pushed image, signs it keyless,
attaches SLSA provenance (the container generator, an isolated job), and
then promotes: `crane copy` by digest into this project's Artifact Registry
and `cosign sign --key gcpkms://...` with the key in `signing.tf`, in the
layout the launcher reads. The promote job authenticates as the
`github-release` service account through the GitHub OIDC pool in
`terraform/github-release.tf`, which admits only `release.yml` runs on
GitHub-hosted runners on `v*` tag refs of this repository (by name and by
GitHub's ids for it and its organization); terraform grants the key to
nothing else, though the project's owners could, which is why the clients
hold the image to the keyless signature and the provenance too. The
TEE build gets the tag and commit as build arguments and the image carries
them as `TEE_IMAGE_VERSION` and `TEE_IMAGE_COMMIT` in its environment
(attested in `submods.container.env`) and as OCI labels; promote refuses
an image whose stamp is not the tag it is releasing. The last job writes
the GitHub Release for the tag: image digest, base digest, run, the
verification commands. Its step summary prints the `terraform.tfvars`
lines for the roll; the digest is identical on ghcr.io and in Artifact
Registry (`VERIFY.md`, "How the image is built").

`bash build.sh` runs the same two builds locally, without a push (gzip layers,
so a different digest, and no stamp), for iterating on the tree.

Both Dockerfiles build `stream-reader` (`workload/reader/`, Go, no cgo,
the pinned toolchain image) and place it at `/app/bin/stream-reader`: the
reader the producer decodes a live stream through, which keeps the time
the sender gave each frame (its RTCP sender reports) beside the decoded
frame so the phone's view and an external camera's line up on their
senders' clocks (`workload/producer/sync.py`). The relay is configured to
pass those times on (`useAbsoluteTimestamp` on `cam`, and on the external
camera's path when the producer adds it). Without the binary the producer
falls back to decoding with ffmpeg, timed by arrival; `/statz` says which
under `views` (`timing`: `ntp` or `arrival`), and the overlay's first HUD
line ends with `clock ntp` or `clock arrival`. A sender whose clock is more
than 10 s from the enclave's is timed by arrival too (`clockSkew` in the
counters); one that never reports is arrival-timed after a second
(`arrivalTimed`). The grid counters `frameDup`, `frameEarly` and `frameGap`
say how the frames sat on the 30 fps grid: repeats for a slow sender, drops
for one above 30 fps, jumps across reconnects. A sender below 30 fps (a
phone that stepped its upload down to 20, 15 or 10 fps because it could
not keep up with the view) arrives as repeats, and the keypoint picks move
off them: `poseRepeatDeferred` and `facePoseRepeatDeferred` count the
picks that moved to the next distinct frame (`workload/pixel/cadence.py`,
`FreshPicker`); `poseSubmitted` and `facePoseSubmitted` should stay near
nine a second while they climb. A frozen picture (a paused camera) shows
as the deferred counters stopping while the submitted ones go on: the
cadence is kept with repeats after one slot's wait.

The reader never decodes a frame whose reference is missing. A unit that
arrived damaged (an RTP packet of it missing, or one it could not
depacketize), or that comes while ffmpeg is more than a second behind the
stream (`stream-reader -queue`), is left out with every unit after it up
to the next whole keyframe (`workload/reader/gate`); what was already
queued is still decoded. A stall therefore costs frames - repeats on the
grid, or a `frameGap` - and never hands the keypoint models or the view a
smeared picture. Every record says what the reader has lost and left out
on its connection so far, and the producer keeps it per view:
`readerPacketsLost`, `readerErrors` (packets it could not read or
depacketize), `readerUnitsDropped` and `readerUnitsSkipped` (units ffmpeg
gave no frame for) in the counters, `readerQueued` and `readerPending`
(units waiting for ffmpeg and inside it) in the gauges, each with `face`
in front for the phone's view beside a fixed camera and `faceView` for the
connector's front-facing camera. On a clean stream the counters stay
absent and the gauges near zero. `stream-reader -threads N` decodes N
frames at once, for a stream too heavy for one thread, each thread past
the first holding the picture a frame longer; the producer passes none,
so every view decodes on one thread with each frame out as soon as it can
be.

The view returned to the phone is published in four renditions by one encoder
process (`--overlay-renditions hi,half,small,lean` in `tee/entrypoint.sh`;
`workload/producer/overlay.py`, `RENDITIONS`): `hi` is the canvas at 30
fps and 6M on the relay path `overlay`, `half` the canvas at 15 fps and 3M
on `overlay-half`, `small` three quarters of the canvas (540x960) at 15
fps and 1700k on `overlay-small`, `lean` the same picture at 850k on
`overlay-lean`. Each is its own WHEP route on the slot (`/overlay-half/whep`
and so on, the same capability, gate and evidence as `/overlay/whep`),
and the phone moves between them by opening the next before it closes
the one it has; eviction is per path, so the reader it is leaving lives
until it hangs up. `GET /overlay/status` lists them under `renditions`
(name to route) and, while a session publishes, `overlay.renditions`
(name, size, fps, bitrate, path). Expect about 2.1 of the VM's cores for
the four (720p30 about one, 720p15 half, the two 540p15 a third each);
`overlayWrite` p95 on `/statz` is the pipe write into that process and
stays under 5 ms - a climbing p95 there means the encoders are falling
behind the renderer's tick, and `overlayPublisherRestarts` says whether
the process died. With `--overlay-renditions hi` (the default outside the
image) the command is what it always was.

The regional motion descriptors are measured in a process of the
producer's own (`workload/pixel/descriptor_process.py`): the producer
starts it at the warm-up, hands it each decided frame's luma and four
keypoints over a pipe, and reads the numbers back; it has no socket, no
file and no model, and goes when the producer does. It holds a frame for
the length of the request that brought it; what it keeps for the next
pair (the patches warped from the frame before) is dropped when a run
ends and again when the next begins. The frames a pose row
releases together travel together, and so does whatever piled up while
the producer's thread waited its turn, so the stage's cost to the producer
is one write and one read a batch. On `/statz`: `descriptors` is a frame's
share of its batch's round trip and `descriptorsCompute` the child's own
time for it (the first should stay near the second, well under the 33 ms
of a frame); `descriptorsBatch` the last batch's frames;
`descriptorsLagS` how far behind the newest decoded frame a frame's
descriptors leave for the analysis (a few hundredths of a second);
`descriptorsQueued` the frames waiting, of the queue's 36 (a little over a
second: a stage that cannot keep up loses frames, `descriptorsDropped` and
on the 6 fps grid `descriptorsDroppedGrid`, rather than run seconds behind
the stream). `descriptorProcessRestarts` counts children replaced (one
that died, or had a batch out for five seconds), and
`descriptorProcessFallbacks` and `descriptorsInThread` the arithmetic gone
back to the producer's own thread for want of a child, where it competes
for the interpreter as it did before: a session that counts either is one
to look at. `python workload/pixel/descriptor_bench.py` measures the stage
by itself beside threads that do nothing but hold the interpreter, as a
thread and as the process.

The connector's tunnel gateway (`masseuse-camlink-gateway`, pinned in
`camlink.lock`) has two relay listeners beside its WebSocket (8090) and its
control API (8091), both loopback. The relay listener, `127.0.0.1:7441`,
follows the one target the producer sets (`POST /target`): a camera on the
person's home network as the body view. The own listener,
`127.0.0.1:7442` (`-own` in `tee/entrypoint.sh`), carries every connection
to the connector's own endpoint `127.0.0.1:7443` whatever the target: the
connector's camera (`camera`) and front-facing camera (`face`, MediaMTX
pulling through it on the `face-ext` path, `workload/producer/external_source.py`),
and the phone's picture published into the connector's `phone` path
(`workload/producer/share.py`, one `ffmpeg -c copy` through a pinned TLS
bridge of the producer's). `GET /status` on the control API says
`ownStreams`, how many such connections are being relayed; `/ingest/status`
says `share` (the picture going to the computer) and `faceSource` (the
connector's camera as the inset), and `/statz` the same plus `views.faceView`
(the third decoder, present only while a face source is attached) and
`overlay.view.faceSource`. With nothing chosen in the connector both are
off and the slot runs as it did without them.

Put the digest into `terraform.tfvars` (`container_image` and
`container_image_digest`): that is the deployment's pin, what the VM boots
and which principal may read the weights. The trainer's policy does not
take the digest: it pins the signing key (`image_signatures`) and, once
every running image is stamped, a floor (`min_release`); a roll changes it
only when the floor moves. While rolling from one digest to another, list
the new one in `candidate_image_digests` first so its VM can read the
weights on its first boot.

## 3. The weights

The models bucket (`terraform output models_bucket`) holds the detector and
keypoint model weights under `detectors/` and `hf-bf16/`, and the pinned
analysis bundle under `analysis/`. The enclave copies them into the
`/models` tmpfs at boot with the credential its attestation earns (about
3.3 GB): exactly the objects `models.lock` names, each refused unless its
size and SHA-256 are the lock's, and nothing the lock does not name.
Weights are copied in by an operator once; of the slots, only an attested
image digest can read them afterwards (the project's owners can, as owners
can). A change to the weights is a release: copy the new objects in, run
`python3 workload/producer/tee_models.py --bucket <bucket>
--write-models-lock models.lock` against the bucket (it hashes every
object as it streams), and tag the commit that carries the new lock.

## 4. Boot

```sh
cd terraform
terraform apply -var vm_running=true
```

Under three minutes later the launcher starts the container. Watch:

```sh
gcloud compute instances get-serial-port-output masseuse-video-tee-slot-0 \
    --zone us-central1-a --project prod-masseuse-video-tee | grep -E 'entrypoint|tee:|tee-models|caddy|launcher'
gcloud logging read 'resource.type="gce_instance"' --project prod-masseuse-video-tee --limit 50
```

Expected order: caddy up → mediamtx advertising the static IP → weights
copied (`tee-models: done`) → `tee: serving https://slot-0.tee.masseuse.ai`
→ `tee: attestation token refreshed ... tlsNonce=yes` once the certificate
lands. (On the production image only the launcher's own log reaches Cloud
Logging; the container's output does not leave the enclave.)

## 5. Verify

```sh
HOST=slot-0.tee.masseuse.ai
curl -sS https://$HOST/healthz
curl -sS https://$HOST/evidence-key | jq
curl -sS "https://$HOST/attestation?nonce=$(head -c 24 /dev/urandom | base64 | tr '+/' '-_' | tr -d =)" | jq .token -r | cut -d. -f2 | base64 -d 2>/dev/null | jq
openssl s_client -connect $HOST:443 -servername $HOST </dev/null 2>/dev/null | openssl x509 -pubkey -noout | openssl pkey -pubin -outform DER | openssl dgst -sha256 -binary | base64 | tr '+/' '-_' | tr -d =
```

The last line is the TLS SPKI hash; it must equal the second entry of the
attestation token's `eat_nonce`, the first entry must equal
`sha256(evidence-key.publicKey)`, and the third and last is the nonce the
command sent. `verifier/` automates all of it (`VERIFY.md`).

Then the trainer: with the slot's origin in its slot list and its policy
listing the digest, a phone session on masseuse.ai leases the slot,
verifies the attestation, publishes over WHIP and renders the overlay over
WHEP. `GET https://masseuse.ai/api/tee-policy` shows what the clients
enforce.

## On demand: boot on tap, stop after the session

An `a3-highgpu-1g` Spot VM costs real money every hour it is up, so a slot
exists only while a session needs it. Nothing in this project keeps it
running between sessions.

- **Start.** When a masseuse.ai visitor taps *Enable camera*, the page asks
  the trainer to wake a slot before it even asks for the camera permission;
  the trainer calls `instances.start` on the first free slot. The trainer's
  runtime service account is the one identity that may do this: a custom
  role with `compute.instances.get/start/stop` bound *per instance*
  (`terraform/trainer-iam.tf`, `masseuseVideoTeeSlotOperator`) plus `actAs`
  on the VM's own service account, which starting a VM that runs as one
  requires. It holds no other permission in this project. During the boot
  the phone runs an on-device skeleton. There is no Cloud Run fallback:
  video is processed in the attested enclave or on the phone, nowhere else
  (a user who opens a live stream sends the enclave's view on to the
  destination they named; the processing is still the enclave's, README
  "The live stream").
- **Stop, part one: the enclave decides.** The producer's idle watchdog
  exits 0 when no lease is held and nothing is working for `TEE_IDLE_EXIT_S`
  (60 s; a page refresh reconnects inside that), or `TEE_BOOT_IDLE_S`
  (300 s) after a boot that never gets a lease at all. The trainer's
  `/teardown` on session release drains for the same 60 s. Either way the
  container ends, Caddy and MediaMTX with it, and the slot stops answering.
  `/warmup` polls count as interest while a lease could still follow; they
  never keep an idle slot alive past `TEE_BOOT_IDLE_S`. A session's
  `/stop` (the trainer ending a run, or restarting it on a camera change)
  is answered once the run has let go of the slot, up to `STOP_WAIT_S`
  (5 s): `{"status":"stopped"}`, or `"stopping"` when the wind-down
  outlasted the wait; the `/produce` that follows then lands first time
  instead of a 409 against the run still winding down. The lease stands
  through a `/stop` (the phone's legs, the connector and the session's
  record are the session's still), but nothing works under it until the
  next `/produce`, and the idle clock runs from the stop: a trainer that
  stops and comes back with neither a `/produce` nor a `/teardown` does
  not keep the slot up for the lease's hours. `/stop` and `/teardown`
  may name their session (`?session=`); one that names another session
  than the lease's is refused (`409 lease mismatch`, counted as
  `leaseMismatch`) and the slot is untouched, since a session's release
  can land after the next session's lease (2026-09-17: the next session
  lost its lease, and its camera link, to the previous one's teardown).
  Until then, `/stop` cleared the lease outright, which also closed the
  session's record at every camera change.
- **Stop, part two: the VM.** What happens next is the launcher's
  (go-tpm-tools `launcher/launcher/main.go` `getExitCode` and the image's
  `exit_script.sh`). The **debug image always holds** the VM after any
  exit ("VM remains running"). The **production image** powers off two
  minutes after a clean exit under `Never` or `OnFailure`, and after a
  crash under `Never`; but a crash under `OnFailure`, or any exit under
  `Always`, is `shutdown --reboot +2`: a *guest reboot*, which breaks the
  H100's attestation binding until a full stop/start (the rule below). So
  production runs `Never`, and the trainer's reaper does the actual
  stopping on both images: for an unleased slot it polls the VM's state
  and, while the VM is RUNNING past its boot grace, probes a control route
  that does not count as interest to the idle watchdog; 90 s of silence
  means the enclave exited or the slot is wedged, and it calls
  `instances.stop` with `discardLocalSsd`. It never stops an enclave that
  answers and never touches a leased slot.
- **Backstop.** The sweeper (below) stops any slot RUNNING longer than
  `slot_max_uptime_hours` (7), in case all of the above fail.
- **Terraform and the power state.** `vm.tf` has `ignore_changes =
  [desired_status]`: the trainer's starts and the enclave's stops are not
  drift, and `vm_running` only sets the state at create. By hand:
  `gcloud compute instances start masseuse-video-tee-slot-0 --zone us-central1-a`
  and `gcloud compute instances stop ... --discard-local-ssd=true` (the a3
  has local NVMe and a plain stop is refused; the google provider never
  sends `discardLocalSsd`, hashicorp/terraform-provider-google#26173).
- **Preemption.** A Spot preemption leaves the VM `TERMINATED`
  (`instance_termination_action = STOP`). Mid-session the trainer starts it
  again and the same session waits on-device through the reboot, then
  attests the new boot afresh. A preemption between sessions costs nothing.
- **Bounds on starting.** Every start is a multi-minute A3 boot billed from
  its first second, so the trainer allows a few starts per slot per
  interval and a daily cap across the pool; a start the API accepts that
  leaves the VM `TERMINATED` shortly after is a Spot stockout, and after a
  few of those the slot is benched briefly and the session shows the busy
  copy.
- **Cost floor per session.** About three minutes of boot, the session,
  60 s of grace, the reaper's ~90-105 s to call the silence final and the
  ~45 s stop, all Spot.

## Boot time

Start request to a leased slot is about **2 min 50 s** when Spot places the
VM at once. The launcher logs each stage with a timestamp (Cloud Logging,
`confidential-space-launcher`), so the budget is known:

| from `instances.start` | stage | took |
|---|---|---|
| 0:00 | Compute finds a Spot H100 host and powers the TDX VM on | 34 s |
| 0:34 | firmware, COS kernel and systemd, measured boot, network; launcher "Boot completed" | 48 s |
| 1:22 | launcher reads the launch spec, starts `cos-gpu-installer` | 1 s |
| 1:23 | GPU driver: download, userspace install, `insmod` and persistenced | 39 s |
| 2:02 | the image pull, 2.8 GiB in 22 zstd layers | 25 s |
| 2:26 | GPU attestation binding measured, signature cache, first token, container created | 8 s |
| 2:35 | entrypoint: EAB minted (0.5 s), Caddy, MediaMTX and the producer serving | 1 s |
| 2:36 | 3.3 GB of weights GCS → tmpfs (about 760 MB/s), under the torch import that already runs | 4 s |
| 2:40 | weights loaded, CUDA context, model built | 8 s |
| 2:48 | trainer's warm-up poll sees `ready`, attests, leases | 3 s |

Half of it is the platform below the launcher (Spot placement, TDX VM
start, COS boot), and the part that varies between boots. A quarter is the
NVIDIA driver, installed on every boot because Confidential Space keeps
nothing between boots by design (the stateful partition is encrypted with
a per-boot key, so there is no driver cache and no image cache). The image
pull is the one part that is ours, and it is what the image layout is
for:

- Base `ubuntu:24.04` rather than a CUDA base image: torch loads the
  `nvidia-*` wheels it bundles, Ubuntu's ffmpeg does not link the toolkit,
  and `libcuda` / `nvidia-smi` come from the launcher's driver mount at
  `/usr/local/nvidia`.
- The torch set is downloaded once and partitioned greedily by size into
  five layers, because the launcher fetches layers concurrently but unpacks
  one at a time: five 500 MB layers fetch in parallel where one 3 GB layer
  was a single stream followed by a single-threaded unpack.
- Every layer is zstd (`compression=zstd,compression-level=3,force-compression=true`),
  which COS's containerd unpacks 2-3x faster than gzip.
  `--provenance=false --sbom=false` keeps the push a single OCI manifest,
  so `image_digest`, cosign and the WIF condition stay one digest.
- The boot disk is `pd-ssd`: containerd syncs each layer to disk as it
  commits it, and `pd-balanced` at 100 GB was the bottleneck for the unpack.

The enclave's own start overlaps what it can: the producer runs its
warm-up as soon as it serves rather than waiting for the trainer's first
poll, the entrypoint starts the producer before the weights have finished
copying (the torch import overlaps the copy), and the model build waits on
a `.complete` marker. The warm-up (`bootMs.firstInference`) is where the
two forwards are captured as CUDA graphs and each graph is checked against
its eager twin on a synthetic frame; the log line
`detectGraph=on poseGraph=on detectParityPx=... poseParityPx=...` (and the
gauges of the same names) says which path the slot is running. A graph that
fails to capture or to agree runs eagerly for that boot, counted as
`graphCaptureFailed` or `graphParityFailed`; the slot serves either way.

## The stop/start rule

Never *reboot* the guest (`sudo reboot`, `gcloud compute instances reset`).
On H100 + TDX the GPU's attestation binding is lost across a guest reboot
and every token afterwards fails GPU attestation until the VM is fully
stopped and started (the known issue on the Confidential Space deploy
page). `tee-restart-policy` is a trap here: `Always`, and `OnFailure` after a
crash, make the launcher exit 3 and the image run `shutdown --reboot +2`,
a guest reboot. Production therefore runs `Never` (clean exit and crash
both power off; the next tap does a real start), and the debug image holds
the VM after any exit for the trainer's reaper to stop. To recover a VM
with a broken binding: `gcloud compute instances stop
--discard-local-ssd=true` then `start`.

Launch-spec details that each end in "Workload completed" and a shutdown
two minutes later if wrong:

- `tee-mount`'s `size=` is plain bytes (`8589934592`), not `8G`.
- `tee.launch_policy.allow_mount_destinations` is colon-separated
  (`/models:/run/tee`); with a comma the launcher sees one path and refuses
  both mounts.
- `tee.launch_policy.monitoring_memory_allow` is deprecated in favour of
  `hardened_monitoring` / `debug_monitoring`; the image sets the new pair.
  Their values are `none`, `memoryonly` or `all`.
- The WIF `external_account` credential names no project, and
  `google-cloud-storage` will not build a client without one; the
  entrypoint exports `GOOGLE_CLOUD_PROJECT` from the metadata server.
- `/models` is its own tmpfs, so the weights are staged in
  `/models/.partial` and renamed into place; staging next to `/models` is a
  cross-device rename the kernel refuses (EXDEV).
- The container shares the VM's network namespace, so the producer binds
  `127.0.0.1:8080` and only Caddy (:443) and MediaMTX's ICE port (:8189)
  face the network. The firewall allows exactly those.
- `google_workflows_workflow` defaults to `deletion_protection = true` in
  the google provider; the sweeper sets it false.

## Debug conveniences (`debug_mode = true`)

Never for production; the debug WIF provider and the soak service account
exist only while this is on, and the clients' policy refuses the debug
posture.

- `confidential-space-debug` image: container stdout in Cloud Logging and
  on the serial console; memory metrics; SSH via IAP with OS Login
  (`gcloud compute ssh masseuse-video-tee-slot-0 --tunnel-through-iap`),
  then `sudo ctr -n k8s.io containers list` on the host, and the driver's
  own tools from where the launcher installed them:
  `sudo /var/lib/nvidia/bin/nvidia-smi --query-gpu=clocks.sm,power.draw,temperature.gpu,utilization.gpu,clocks_throttle_reasons.active --format=csv`
  (not on the host's `PATH`) reads the GPU's clocks and power while the
  workload runs.
- The producer's control plane through the same tunnel:
  `gcloud compute ssh ... --tunnel-through-iap -- -N -L 18080:127.0.0.1:8080`
  puts the producer's loopback port on the laptop. Control routes want a
  Google ID token for the slot's origin from a listed invoker; in debug
  mode the `masseuse-video-tee-soak` service account is one
  (`gcloud auth print-identity-token --impersonate-service-account=$(terraform output -raw soak_service_account) --audiences=https://slot-0.tee.masseuse.ai --include-email`).
  The verifier runs through the same tunnel with `-fetch-base
  http://127.0.0.1:18080 -allow-debug`; the two TLS checks report themselves
  unverifiable (a tunnel ends at the producer, not at Caddy), so the run
  cannot pass, which is the point of the flag being debug-only.
- The host key changes on every boot (the disk is ephemeral):
  `ssh-keygen -R compute.<instance id> -f ~/.ssh/google_compute_known_hosts`.
- The certificate is publicly trusted in debug mode too (Google Trust
  Services), so a phone can test the debug slot as is.
- The `attestation-debug` WIF provider admits `dbgstat == 'enabled'`.
- The pose graph batch bench (`workload/pixel/pose_bench.py`): with the
  slot `TERMINATED`, `gcloud compute instances add-metadata
  masseuse-video-tee-slot-0 --zone us-central1-a
  --metadata='^;^tee-env-POSE_GRAPH_BENCH=1,2,4,8'` (the `^;^` prefix
  changes gcloud's list separator, which is otherwise the comma the value
  needs), then start it by hand. The order given is the order run, so
  `8,4,2,1` on a second boot tells a batch effect from a drift over time.
  The boot runs its usual capture and parity check, then for each batch size
  captures a graph over that many pose crops, times it, checks every slot
  of the batch against the production batch-of-one graph and frees it,
  and prints one line per batch to Cloud Logging:
  `poseBench batch=8 graph=on captureMs=... replayMs=p50/p95 gpuMs=...
  perCropMs=... cropsPerS=... parityPx=... parityScore=... memMiB=...
  detectBehindMs=... pose1BehindMs=...` (`replayMs` is wall time to
  completion, `gpuMs` the device time between CUDA events, `memMiB` what
  the graph reserved, the two `Behind` figures how long a detector replay
  and a batch-of-one replay take when queued right behind a batch replay
  on the same stream). `poseBench before/after batch=1` lines bracket the
  run with the production graph's own timing; `after` also carries
  `driftPx`, the production graph's result before against after, which
  must be 0. A batch whose capture fails is a `graph=off` row with eager
  timing. The bench lengthens the boot by about a minute and nothing of it
  survives it: the graphs are released before the slot serves. The knob
  has no default in the image and no Terraform sets it; the metadata
  entry is dropped by the next `terraform apply` (and the flip replaces
  the instance), so it never follows the slot into production.
- The pose load bench (`workload/pixel/pose_load.py`): the same kind of
  knob, `tee-env-POSE_LOAD_BENCH=9,9,120` (body cadence, face cadence,
  seconds; `9,0,60` is the body alone), run after the batch bench. It
  drives the booted models the way a two-camera session does - both views'
  frames arriving on a wall-clock 30 fps grid, the pose frames picked by
  the producer's own picker (3-4-3 at 9 fps), one bounded queue and worker
  per view as the producer has, the detector on every
  `POSE_DETECT_STRIDE`-th step, one frame at a time through the graphs -
  and prints one line: `poseLoad views=body@9,face@9 seconds=120.0
  depth=4 steps=2160 drops=0/0 stepMs=p50/p95 lockWaitMs=p50/p95
  queueWaitMs=p50/p95 busy=0.85 stepsPerS=18.0 gpuUnderLoad=clockMin=
  1980MHz/powerMax=652W/tempMax=61C/utilMean=100%/throttle=0x0 gpu=[clock/
  power/temp/util/throttle reasons before] -> [after]`; `gpuUnderLoad` is
  nvidia-smi sampled at a quarter, half, three quarters and 95% of the run,
  the lowest SM clock, the highest power and temperature, the mean
  utilization and every throttle reason seen. The same numbers are gauges
  on `/statz` (`poseLoadBodyDrops`, `poseLoadFaceDrops`, `poseLoadStepP50Ms`,
  `poseLoadStepP95Ms`, `poseLoadQueueWaitP95Ms`, `poseLoadBusy`,
  `poseLoadStepsPerS`, `poseLoadSeconds`, `poseLoadErrors`,
  `poseLoadGpuClockMinMhz`, `poseLoadGpuPowerMaxW`, `poseLoadGpuTempMaxC`,
  `poseLoadGpuUtilMeanPct`, `poseLoadGpuThrottle`), which is how a
  production-posture slot, whose stdout goes nowhere, reports it (its
  control routes take the trainer's token: an operator reads `/statz` with
  an ID token minted for the trainer's service account, which needs
  `roles/iam.serviceAccountTokenCreator` on it for the time of the read).
  A slot holds the 9 + 9 fps load when, over 120 s, `drops` is `0/0`,
  `stepMs` p50 is at or under 52 ms (the H100's 46 ms replay plus the
  upload, crop and copy back; a step that also carries a detect costs
  about 8 ms more, and since one step in `POSE_DETECT_STRIDE` does, the p95
  is that step's cost - 56 ms - at any stride under 20, so it says what a
  detect costs, not whether the GPU keeps up), `queueWaitMs` p95 is at or
  under 60 ms (a step behind the other view's), `busy` is at or under 0.90
  and `poseLoadGpuThrottle` is 0 (`0x4` is the software power cap, and the
  slot runs near its 700 W under this load). Run it twice, one of them a
  cold boot: the first minute after a
  cold start has shown a pose step at 105 ms once. A bench of 120 s
  lengthens the boot by that much; a hand-booted slot with no lease exits
  after `TEE_BOOT_IDLE_S` (300 s), so raise that in the same metadata for
  a longer run. Nothing of it survives the boot: the workers are joined
  and the tracker's session state cleared before the slot serves. A step
  that raises is counted (`errors=`, `poseLoadErrors`), a bench that fails
  to run is a `poseLoad: failed:` line and a `poseLoadFailed` count, never
  a lost boot. If the gate fails, the ladder is: `POSE_DETECT_STRIDE` 3 to
  5 (six detects a second fewer), then the face view to 6 fps
  (`--face-pose-fps 6` in `tee/entrypoint.sh`, the phone's face moves
  little), then the body to 7.5; each step is a new image roll. Measured
  so far, `9,9,120` on the H100, two cold boots each: v0.5.0 (stride 3)
  held `drops=0/0` at `stepMs=48.4/56.3`, `queueWaitMs` p95 61 ms,
  `busy=0.916`, `stepsPerS=18.0`, over the busy line, which is what took
  the image to stride 5; v0.5.1 (stride 5) held `drops=0/0` at
  `stepMs=48.2/56.2`, `queueWaitMs` p95 60.3 ms, `busy=0.895`, the SM
  clock flat at 1980 MHz, power at most 550 W of 700, throttle `0x0`. The
  queue-wait p95 sits on its line by construction: the bench starts both
  views' grids aligned, so on every shared slot one step queues behind the
  other view's whole step (56 ms with a detect) plus jitter; `9,6,120`,
  where fewer slots coincide, measured 56.5 ms and `busy=0.765`.
- The audio load bench (`workload/audio/audio_bench.py`): with the pose
  load bench only, `tee-env-AUDIO_LOAD_BENCH=off|cpu|cuda[,threads]` runs
  the audio stage for the same seconds on a synthetic stream paced in real
  time - the classifier alone (`off`), or with the second tagger on the
  CPU (`threads` torch threads, 4 when unnamed) or on the GPU as captured
  graphs - and prints one line: `audioLoad mode=cpu seconds=120.0 hops=240
  hopMs=p50/p95 misses=0 lagP95S=... cpuPerS=... windowsS=2/3
  tagger=windows/dropped taggerMs=p50/p95 taggerLagS=p50/p95 threads=4
  graphed=no`, also as `audioLoad*` gauges on `/statz`. Compare three
  boots of `9,9,120`: `off`, `cpu` and `cuda`. The stage holds with the
  tagger when `misses` is 0, `hopMs` p95 stays under half the 0.5 s hop,
  `lagP95S` under 0.5 s, the tagger drops nothing and its `taggerLagS` p95
  stays under its 1 s hop, and the pose bench's own gate above still
  passes (`drops=0/0`, `busy` at or under 0.90) against the `off` boot.
  `cpuPerS` against the `off` run is the tagger's CPU cost. The tagger
  reads the windows a session's does (`--beats-windows-s`, 2 s and 3 s in
  `tee/entrypoint.sh`): each second it tags the 2 s window, then the 3 s
  one, on the same thread with the same torch threads, one engine each, so
  its compute each second is the two windows' together, the 3 s window's
  the larger part, and the process holds the checkpoint once per window
  (the boot's `beatsReady` loads both). `taggerMs` mixes the two windows;
  `taggerLagS` is mostly the 3 s window's, whose wait includes the 2 s
  window's compute; `tagger` counts windows of both lengths. The hop's
  own cost grows by one FFT of a second on every other hop (the
  `audioSpectral` stage), small beside the classifier. The bench does not
  load a session's CPU side (the decode, the descriptors, the annotated
  view, the analysis process), which a CPU tagger competes with: after a
  roll, the first session's `/statz` (`audioErrors`, hop timings,
  `beatsDropped`, `beatsLagS` and the 3 s window's `beatsW3LagS`, the
  `beats` and `beatsW3` stages, the pose drops and the annotated view's
  frame rate) is the test of that, against a session on the release
  before.

## Image signing (`terraform/signing.tf`)

Every image digest is signed with the project's Cloud KMS key
(`masseuse-video-tee-cosign/image-signer`, `EC_SIGN_P256_SHA256`,
`prevent_destroy`), through `cosign sign --key gcpkms://...` with the two
annotations Confidential Space requires (`dev.cosignproject.cosign/sigalg`,
`dev.cosignproject.cosign/pub`), no Rekor upload. Terraform grants
`cloudkms.signerVerifier` on the key to the release workflow's identity
alone (`github-release`, `terraform/github-release.tf`), and that can only
be assumed by a tag build of this repository on a GitHub-hosted runner.
The project's owners can grant themselves the role (every use of the key is
in the Data Access audit log, `terraform/main.tf`), so the signature says
an image went through this project; the release workflow's keyless
signature and SLSA provenance, which the trainer and the connector check,
say who built it. The signature is a tag on the image's own
repository (`.../masseuse-video-tee:sha256-<digest>.sig`), which is
therefore what `tee-signed-image-repos` names. cosign 2.x writes that
layout; the keyless signature on ghcr.io is cosign 3's bundle format, which
the launcher does not read and does not need.

The key's fingerprint (hex sha256 over the DER public key, which is what a
token reports in `submods.container.image_signatures[].key_id`) is
`terraform output image_signer_fingerprint`; the PEM is
`image_signer_public_key_pem`. Both are in `VERIFY.md`.

Enforcement is `require_signed_image = true`: the VM gets
`tee-signed-image-repos` naming the image repository, which makes the
launcher pull `sha256-<digest>.sig` from it at every token mint and put the
verified signatures into the attestation (`submods.container.image_signatures`).
The launcher itself does not refuse an unsigned image (it logs the miss and
mints a token with no signatures); the refusals are downstream, where they
are checked: the production WIF provider's condition demands a signature by
the key before the image can read the weights, and the trainer's and the
clients' policy (`imageSignatures`) refuse to lease or send media to a slot
whose token carries none. A signature by the key is not the last word on
an image either: the trainer and the connector also require the release
workflow's keyless signature and SLSA provenance for the digest
(`requireProvenance`), which nobody holding the project can make.

## Session records (`workload/producer/record.py`)

A leased session writes its record to `gs://$TEE_CAPTURE_BUCKET/{account
uuid}/estim_sessions/{session uuid}/enclave/` (README, "Session
records"): the trainer's lease carries `record.prefix` and
`record.partSeconds`, the slot validates the prefix's shape, and every
stream goes out as thirty-second parts (`part-20260915T051230Z.parquet`
or `.jsonl.gz`, named by the UTC second the window starts, the same grid
and names as the trainer's half) as each window closes, on a background
thread, each object created once (`ifGenerationMatch=0`). Parts wait on a
tmpfs (`/run/tee/capture/record/<session>/`) only until they are
uploaded; a slot that dies loses at most the window it was writing, and a
SIGTERM mid-session flushes what is open for up to ten seconds before the
process exits.

- `TEE_CAPTURE_BUCKET` is `var.capture_bucket` (default
  `masseuse-ai-prod`, the trainer's records bucket in its project),
  attested like the rest of the tee-env. The trainer's policy pins it
  (`expectedCaptureBucket`) and the verifier checks it
  (`image.env.TEE_CAPTURE_BUCKET`). Unset (`capture_bucket = ""`), the slot
  keeps no record and answers a lease that asks for one with 400: a
  misconfiguration surfaces as a failed lease, never as a session
  silently unrecorded.
- The writer is the image digest's WIF principal (`terraform output
  capture_writer_principals`), granted `roles/storage.objectCreator` on
  the bucket by the trainer's Terraform from this state; nothing holds
  `objects.delete` there and the bucket has no lifecycle rule. The bucket's
  data-access audit log therefore shows every part with that principal as
  the writer.
- What to look at: `/statz` `tee.lease.record` (the prefix and part
  length of the current lease); the session summary's `record` (per-stream
  rows and parts, `upload.uploaded/existed/failed`, `drained`); the
  counters `recordPartsUploaded`, `recordPartsExisted` (a part that was
  already there, left as it was), `recordPartsFailed` (gave up after six
  tries), `recordErrors`; the logs `record: upload of ... failed for good`.
  `gcloud storage ls gs://masseuse-ai-prod/<uuid>/estim_sessions/<sid>/enclave/`
  from an operator identity with `objectViewer` lists a session's parts;
  `hello.json` says which image it was, `runs/<start>/hello.json` which
  analysis bundle and cameras each production run had, `summary.json`
  how the lease ended and which runs it saw (docs/SESSION_RECORD.md). A
  record is the lease's: it stays open between a session's runs and
  through the trainer's `/stop` between them (the `records` list in
  `/statz`) and closes on `/teardown`, the idle exit, a lease expiry, a
  SIGTERM or another session's lease, logged as
  `record: closed <prefix> (<why>): N rows in M parts, R run(s),
  drained=…`.
- The flat capture (`--sink-dir` files, a named run's `runs/<name>/`
  upload) is unchanged for the local loop and the equivalence gate, and
  `--tee` still forbids `--capture-bucket` and `--overlay-record`: the
  record is the only thing a TEE session writes out.

## The sweeper (`terraform/sweeper.tf`)

The backstop for a slot that did not end itself. `sweeper_enabled = true`
(the default) adds a Cloud Scheduler job (`sweeper_schedule`, default every
15 minutes) that runs a Cloud Workflow which stops any slot RUNNING longer
than `slot_max_uptime_hours` (7; the producer caps a lease at 6, so a
legitimate session can never hit it), passing `discardLocalSsd`. It never
starts a VM: only a visitor's tap does that, through the trainer. The
workflow runs as `masseuse-video-tee-sweeper`, whose only power is a custom
role with `compute.instances.get/stop` and `compute.zoneOperations.get`; it
cannot start, delete or reconfigure a VM and cannot read anything the
enclave holds. `gcloud workflows run masseuse-video-tee-sweeper --location
us-central1` runs it by hand and returns the list of instances it stopped.

## The verifier (`verifier/`, `VERIFY.md`)

`go build ./verifier` gives a standalone checker anybody can point at a slot
(`-origin https://slot-0.tee.masseuse.ai`, with `slsa-verifier` on `PATH`,
plus `-expect-release vX.Y.Z` on a roll); it fetches `/attestation` with a
fresh nonce and `/evidence-key`, verifies the RS256 signature against
Google's JWKS and checks every claim the clients do plus the TLS SPKI
binding (the browser cannot see its certificate; this can), holds the
environment the deployment sets at boot to what production sets
(`TEE_REQUEST_SEAL` `v1`, exactly the trainer as
`TRAINER_INVOKER_SERVICE_ACCOUNT`) and reports the rest it may set, reads
the release stamp off the attested environment, runs `slsa-verifier` for
the running digest against this repository at that release and compares
the provenance's commit to the stamp's, and optionally re-runs `cosign
verify`. A run that cannot check the signature (`-signer-key-ids`
defaults to the release key) or the provenance (no `slsa-verifier`, an
unstamped image, a provenance naming no commit) does not pass.
`-allowed-digests` pins a list when one is wanted; the default reports the
digest and relies on the signature, the stamp and the provenance. `go test
./verifier` covers the checks against a fake slot and a stub
`slsa-verifier`.

## Certificate authority (`tools/gts-acme-test.sh`)

Every boot mints a new TLS key and certificate inside the enclave and both
die with it. That is not a convenience choice: the only storage that could
carry a key across boots lives in a project whose IAM owners are the
operators, and an operator holding the slot's TLS key could stand up a
look-alike endpoint. So there is no persisted key, no persisted certificate,
and no "renewal" in the ACME sense: each boot is a first issuance for
`slot-N.tee.masseuse.ai` from a brand-new account.

Let's Encrypt cannot serve that pattern: its limit of 5 certificates per
exact identifier set per 7 days counts every boot, and the renewal
exemption needs the previous certificate, which the slot no longer has.
Google Trust Services documents only per-project request quotas (`newOrder`
100/h, `newAccount` 25/min and 100/h, `newAuthz` 300/h on the ACME side;
`publicca.googleapis.com/requests` 120/min on the EAB-minting API), so
whether an undocumented repetition heuristic exists had to be tested.
`tools/gts-acme-test.sh` is the rig: a throwaway VM reproducing the
enclave's pattern (mint an EAB with `externalAccountKeys.create`, register a
fresh account, order over TLS-ALPN-01 on :443, fresh key and storage every
time), one JSON line per iteration. 72 issuances for one hostname, 64 of
them inside a single hour, no `rateLimited`, no 429; the production chain
is leaf (ECDSA P-256, 90 days) → `WR1` → `GTS Root R1`. Decision: GTS, in
both modes.

How it is wired:

- `main.tf`: `publicca.googleapis.com` enabled; `local.acme_directory_url`
  is `https://dv.acme-v02.api.pki.goog/directory` regardless of
  `debug_mode`. The `acme_directory_url` override still works; pointing it
  at GTS's `test-api` directory makes the entrypoint mint from
  `preprod-publicca`.
- `acme.tf`: `roles/publicca.externalAccountKeyCreator` on every
  digest-pinned `principalSet://.../attribute.image_digest/<digest>` (the
  same list `bucket.tf` grants the weights to) and on no service account.
  Of the slots, only an attested image on TDX with the GPU in CC mode can
  mint an EAB. The project's owners can grant themselves the role and get a
  certificate for a slot's name (every mint is in the Data Access audit
  log); it gets them no session: the trainer sends its token only over the
  TLS key the attestation binds, and the phone seals every request under
  its capability to the attested seal key.
- The entrypoint mints the EAB right before Caddy with the same retry the
  weights get: `externalAccountKeys.create` with the rendered
  `external_account` credential, `b64MacKey` decoded exactly once (the REST
  field is standard base64 of the base64url HMAC the ACME client wants),
  `EAB_KID` and `EAB_HMAC` handed to Caddy through a 0600 file on the tmpfs
  and the environment, never stdout. No EAB after five attempts exits 68.
- The Caddyfile: `eab {$EAB_KID} {$EAB_HMAC}` in the `issuer acme` stanza;
  `disable_http_challenge` stays (TLS-ALPN-01 only).
- DNS: `CAA 0 issue "pki.goog"` on `tee.masseuse.ai`.

Alerting: `serviceruntime.googleapis.com/api/request_count` for
`publicca.googleapis.com` and `quota/rate/net_usage` for
`publicca.googleapis.com/requests`. The ACME-side hourly quotas are not
exported anywhere; they surface only as `rateLimited` in Caddy's log, so a
slot whose token stays at `tlsNonce=no` is the signal.

Found on the way: the lego ACME client cannot pass GTS validation over
TLS-ALPN-01, because its challenge certificate sets `KeyUsage =
keyEncipherment` only and GTS's BoringSSL-based validators refuse to let
such a certificate sign a TLS 1.3 CertificateVerify. The script documents
the one-line patch. It does not affect the enclave (Caddy).

Not done: pinning a shorter `notAfter`. Caddy's `cert_lifetime` could ask
GTS for a 7-day certificate, which would shrink the window a leaked key is
useful for; with the sweeper's 7-hour uptime cap a renewal never runs, so
the SPKI nonce binding would stay safe.

## Rolling an image

Every change to what runs in the enclave is a release, the weights
included (`models.lock`), and a release is what the clients trust: they
pin the signing key and a minimum release, and the trainer and the
connector check the digest's keyless signature and SLSA provenance from
the release workflow at the stamped tag, so a roll touches the trainer's
policy only when that floor moves. The
deployment's own pin is the digest, in this repository's `terraform.tfvars`:

1. Release the image (tag; the workflow builds, stamps, signs, attests,
   promotes and writes the GitHub Release). Take the digest from the
   Release.
2. Here, with no slot running: the new digest into `container_image` /
   `container_image_digest` (the VM's `tee-image-reference`) and the
   previous one into `candidate_image_digests` (so it keeps its WIF
   bindings and can be pinned back), `terraform apply`. The digest set
   changes `capture_writer_principals`, which the trainer's Terraform
   reads from this state to grant the records bucket: `terraform apply`
   there next (`masseuse-trainer/terraform`, `records.tf`), or list the
   new digest in `candidate_image_digests` and apply both sides before the
   roll, so the first session on the new image can write its record. A
   slot whose principal is not yet granted counts `recordPartsFailed` and
   the record's summary names the parts that never left.
3. Hand-boot a slot with no lease (`gcloud compute instances start
   masseuse-video-tee-slot-0 --zone us-central1-a`; the VM's power state is
   not Terraform's after creation, see `vm.tf`) and run `tee-verify
   -expect-release vX.Y.Z` (with `slsa-verifier` on `PATH`) against it
   within the boot idle window; every check passes, `image.release` names
   the tag, `provenance.source` its commit, `image.env.TEE_REQUEST_SEAL`
   `v1` and `image.env.TRAINER_INVOKER_SERVICE_ACCOUNT` the trainer alone.
4. Carry a session end to end from a phone; the trainer's diagnostics show
   the release beside the digest.
5. Record the validation (when `tee-verify` passed, the session) in the
   trainer's test plan (`masseuse-trainer`, `TEST_PLAN.md`). The Release
   keeps what the workflow wrote and, above it, a `## Changes` of a
   sentence or two on what changed, written through the release identity
   that writes this repository. The Release, not this tree, is where a
   digest is written down.
6. Drop the previous digest from `candidate_image_digests` once no slot
   runs it. When the previous release was the last unstamped one, or when a
   release must not be booted again, move the trainer's `min_release` up
   to the new tag and apply there: the clients then refuse the older
   images by their stamp, and a slot still on one is benched.

Pinning back is the same in reverse: the previous digest back into
`container_image_digest`, and, if the floor had moved past it, the floor
back too.

Rolling the gateway alone (a new `masseuse-camlink` release) is the same
with one step in front: `camlink.lock` gets the new tag and the
`masseuse-camlink-gateway_X.Y.Z_linux_amd64` checksum from that release's
signed `checksums.txt`; the image build reproduces the binary at that tag
and refuses any other bytes. A connector older than the gateway keeps
working as long as the frame protocol (`docs/PROTOCOL.md` in that
repository) is unchanged.

## The production flip

Preconditions: the debug posture has carried sessions end to end from a
phone, `slot-N.tee.masseuse.ai` resolves and holds a Google Trust Services
certificate, the on-demand lifecycle has been exercised (tap → boot → live
→ close → the VM reads `TERMINATED` on its own), and the trainer IAM and
the sweeper have applied.

1. In `terraform.tfvars`: `debug_mode = false`, `require_signed_image =
   true`. `terraform apply` replaces the VM (production
   `confidential-space` family, no log redirect, no memory monitoring, no
   IAP SSH rule, OS Login off, `tee-restart-policy=Never`,
   `tee-signed-image-repos` set), destroys the `attestation-debug` WIF
   provider and the soak service account, and tightens the production
   provider to signed images.
2. Trainer: `allow_debug = false`, `require_stable = true`,
   `require_gpu_cc = true`, `image_signatures = [the fingerprint]`.
3. `tee-verify` without `-allow-debug` exits 0 with `cs.dbgstat`,
   `cs.support_attributes.STABLE`, `image.signature` and `nonce.tls-spki`
   all passing. Note it on the running release's GitHub Release.

What the flip forfeits: container stdout. The production image sends
nothing to Cloud Logging, so the producer's status route through the
trainer's control token and the attestation are the only telemetry; a slot
that fails to come up is diagnosed by rebuilding it with `debug_mode =
true`. What it gains: the launcher itself powers the VM off two minutes
after the workload exits, a second path beside the trainer's reaper.

Flipping back to `debug_mode = true` within 30 days of a flip fails on the
`attestation-debug` WIF provider with a 409 (`Requested entity already
exists`): a deleted provider is only soft-deleted, and keeps its name, for
30 days. Undelete it and put it back under Terraform's management before
the apply:

```bash
gcloud iam workload-identity-pools providers undelete attestation-debug \
  --workload-identity-pool=masseuse-video-tee --location=global \
  --project=prod-masseuse-video-tee
```

then an `import` block in a temporary `.tf` file (`to =
google_iam_workload_identity_pool_provider.attestation_debug[0]`, `id =
"projects/prod-masseuse-video-tee/locations/global/workloadIdentityPools/masseuse-video-tee/providers/attestation-debug"`),
applied with `-target='google_iam_workload_identity_pool_provider.attestation_debug[0]'`
(the plain `terraform import` command evaluates the whole configuration
and refuses while the slot instance is absent, because the IAM bindings
keyed on it cannot be known until apply); remove the file afterwards.
The rest of the flip is as above with the values
reversed, `-replace='google_compute_instance.slot["slot-0"]'` while the VM
reads `TERMINATED`, and a second plain apply for the IAM bindings the
replacement re-keys.

## Approving a project (`terraform/hosted.tf`)

A project of someone else's runs released slots with
`terraform/modules/slot` (`deploy/own-project`). It reads the weights and
the analysis bundle from this project only once it is approved here, and
only for the controller it was approved for. Approval is a value in the
git-ignored `terraform.tfvars` and a local apply, recorded like a digest
roll, never a pull request:

```hcl
hosted_slots_pool              = true # from the first approval on, for good
external_slot_projects         = ["<their project>"]
external_slot_service_accounts = ["enclave-slot-vm@<their project>.iam.gserviceaccount.com"]
external_controller_url        = "<the controller's readings origin>"
external_controller_service_account = "<the controller's identity>"
# releases hosted slots may run before the fleet rolls to them; the last
# is the image their deployment is given:
external_image_digests         = ["sha256:<digest>"]
```

A hosted slot's readings are signed with its evidence key, which releases
from v0.20.0 do; until the fleet runs one, approve the release a hosted
slot needs in `external_image_digests`, and clear it once the fleet has
rolled to it or past it.

`terraform plan` then adds the `hosted-slots` pool and its
`attestation-hosted` provider (the first approval only), the models
bucket's read for each approved digest, and the registry read for each
VM account; nothing else changes. `terraform output hosted_slots` is what
their deployment takes: the WIF audience, the bucket, the image and its
signature repository, the digests and the principals their project grants
the ACME account binding to.

The provider's condition is the fleet's production condition, release
signature included, plus an approved project and VM account, the approved
controller's `TRAINER_URL` and `TRAINER_INVOKER_SERVICE_ACCOUNT`, and no
`TEE_CAPTURE_BUCKET`. A slot that attests anything else boots and stops:
no weights, no certificate.

To revoke, remove the project (and its accounts) and apply: its next
exchange is refused, and a credential already exchanged lives out its
hour. Removing the last project keeps the pool and its provider, which
then admit no slot, and drops every grant; `hosted_slots_pool` is what
keeps them, since a deleted pool or provider keeps its name for 30 days
and the next approval would fail with a 409 (as with `attestation-debug`
above). Rolling the fleet's digest rolls the hosted slots' grant with it
(`container_image_digest`, `candidate_image_digests`); a hosted
deployment changes `container_image` to the new digest on its side.

## VPC Service Controls

`terraform/vpc-sc.tf` is the perimeter (restricted services: STS, IAM
credentials, KMS, Storage, Artifact Registry, Compute, Confidential
Computing; egress only to the Confidential Space image project and the
launcher's bucket; operators admitted through an access level). It needs
an organization-level Access Context Manager policy, and
`prod-masseuse-video-tee` has no organization parent, so the perimeter
stays disabled (`vpc_sc_enabled = false`). Moving the project under an
organization and setting `access_policy_id` turns it on; `vpc_sc_dry_run =
true` first, to see what it would have blocked.

The session record crosses the perimeter: the capture bucket lives in the
masseuse's project. `capture_bucket_project_number` (that project's
number) adds the egress rule for it, `google.storage.objects.create` on
that project and nothing else, so the enclave can still add a part once
the perimeter is enforced; left empty, an enforced perimeter would refuse
every upload (the record survives locally in the slot's tmpfs only until
the VM stops). Set it in the same change that turns the perimeter on.
