variable "project_id" {
  description = "The dedicated project for the video TEE (created in Phase 0)."
  type        = string
  default     = "prod-masseuse-video-tee"
}

variable "project_number" {
  description = "Its project number (WIF principal strings need it)."
  type        = string
  default     = "181371164640"
}

variable "region" {
  description = "The home region: the registry, the signing key, the models bucket, the sweeper and the WIF image-prefix condition live here. The slot VMs themselves are placed by slot_zones and may sit in other regions; each such region gets its own subnet and static IPs (network.tf)."
  type        = string
  default     = "us-central1"
}

variable "slot_zones" {
  description = "Where the slot VMs run, round-robin by index: slot-0 in the first zone, slot-1 in the second, slot-2 in the first again. With the default two zones the even slots are in us-central1-a and the odd ones in us-east5-a, so a Spot stockout in one zone leaves the other half of the fleet to lease. a3-highgpu-1g exists in more zones, but its Confidential VM form (Intel TDX with NVIDIA Confidential Computing) is offered in three only: us-central1-a, us-east5-a and europe-west4-c (Confidential VM, Supported configurations). Every zone's region needs an entry in subnet_cidrs."
  type        = list(string)
  default     = ["us-central1-a", "us-east5-a"]

  validation {
    condition     = length(var.slot_zones) > 0 && alltrue([for zone in var.slot_zones : can(regex("^[a-z]+-[a-z]+[0-9]-[a-z]$", zone))]) && length(distinct(var.slot_zones)) == length(var.slot_zones)
    error_message = "slot_zones must be a non-empty list of distinct zone names such as us-central1-a."
  }
}

variable "subnet_cidrs" {
  description = "One subnet per region the slots span (network.tf), keyed by region. Fixed here rather than derived from slot_zones so that reordering the zones never renumbers, and so replaces, a subnet."
  type        = map(string)
  default = {
    us-central1 = "10.90.0.0/24"
    us-east5    = "10.90.1.0/24"
  }

  validation {
    condition     = alltrue([for cidr in values(var.subnet_cidrs) : can(cidrnetmask(cidr))])
    error_message = "Every subnet_cidrs value must be an IPv4 CIDR range."
  }
}

# ---------------------------------------------------------------------------
# Debug vs production
# ---------------------------------------------------------------------------

variable "debug_mode" {
  description = <<-EOT
    true (Phase 4 soak): the confidential-space-debug image, container stdout
    to Cloud Logging and the serial console, memory metrics, SSH via IAP,
    the attestation-debug WIF provider (dbgstat == 'enabled'), and the
    launcher holding the VM after any exit for the trainer's reaper to stop.
    false (Phase 5): the production image family, no log redirect, no
    monitoring, no SSH rule, no debug provider, tee-restart-policy=Never
    (the launcher powers the VM off two minutes after any exit). Both modes
    issue from Google Trust Services. The trainer's TEE_POLICY_JSON must
    agree (allowDebug / requireStable).
  EOT
  type        = bool
  default     = true
}

variable "slot_count" {
  description = "How many slot VMs (slot-0..N-1), spread over slot_zones by index. Each is one a3-highgpu-1g Spot VM with its own static IP and hostname, TERMINATED until a visitor needs it; the count is the number of visitors the fleet can serve at once. An idle slot costs its boot disk and its reserved IP (about $24 a month); a new one boots once when created (vm.tf). Spot H100 quota is 64 per region."
  type        = number
  default     = 20

  validation {
    condition     = var.slot_count >= 1 && var.slot_count <= 128
    error_message = "slot_count must be between 1 and 128."
  }
}

variable "vm_running" {
  description = "true asks Terraform to start every slot VM; false leaves the running state alone (the trainer and the enclave's idle exit stop a slot; a stop needs the discard-local-ssd flag the provider cannot send, see vm.tf). The static IP and disk stay either way."
  type        = bool
  default     = true
}

# ---------------------------------------------------------------------------
# The image
# ---------------------------------------------------------------------------

variable "container_image" {
  description = "The TEE workload image by digest: <region>-docker.pkg.dev/<project>/masseuse-video-tee/masseuse-video-tee@sha256:..., the digest a release.yml run promoted (its GitHub Release names it)."
  type        = string
}

variable "container_image_digest" {
  description = "The sha256:... of container_image; the WIF principal that may read the models bucket."
  type        = string

  validation {
    condition     = can(regex("^sha256:[0-9a-f]{64}$", var.container_image_digest))
    error_message = "container_image_digest must be sha256:<64 hex>."
  }
}

variable "candidate_image_digests" {
  description = "Digests being rolled in (or out): they may read the models bucket too, so a new image boots before the VM metadata flips to it."
  type        = list(string)
  default     = []
}

variable "require_signed_image" {
  description = <<-EOT
    Phase 5: the launcher verifies the image's cosign signature at boot
    (tee-signed-image-repos), the production WIF provider demands a
    signature by the KMS key in signing.tf, and the trainer's tee_policy
    should list image_signer_fingerprint. Off while the debug images
    (built before the key) are in use.
  EOT
  type        = bool
  default     = false
}

variable "sweeper_enabled" {
  description = "Cloud Scheduler + Workflows stop a slot wedged RUNNING past slot_max_uptime_hours (sweeper.tf): the backstop for a trainer that died mid-session or a boot the enclave watchdog never reached. On by default; it never starts a VM."
  type        = bool
  default     = true
}

variable "sweeper_schedule" {
  description = "When the sweeper looks (cron, sweeper_time_zone). Every fifteen minutes, all day: a wedged a3-highgpu-1g bills around the clock, so there are no off hours to skip."
  type        = string
  default     = "*/15 * * * *"
}

variable "sweeper_time_zone" {
  description = "Time zone for sweeper_schedule (the schedule is uniform, so it barely matters)."
  type        = string
  default     = "America/Los_Angeles"
}

variable "slot_max_uptime_hours" {
  description = "The sweeper stops a slot that has been RUNNING longer than this. Above the producer's six-hour lease cap so it only ever catches a genuinely wedged VM, not a long legitimate session."
  type        = number
  default     = 7
}

variable "image_signer_fingerprints_extra" {
  description = "Additional accepted signing-key fingerprints (hex sha256 of DER public key) during a key rotation; the current primary version's is always accepted."
  type        = list(string)
  default     = []
}

# ---------------------------------------------------------------------------
# What the entrypoint reads (tee-env-*)
# ---------------------------------------------------------------------------

variable "slot_domain" {
  description = "Slot hostnames are slot-<n>.<slot_domain>, whatever zone the slot is in; the A records live in link-router/terraform/tee-dns.tf, fed by the slot_hosts output."
  type        = string
  default     = "tee.masseuse.ai"
}

variable "trainer_url" {
  description = "Where the slot posts readings: the trainer's Cloud Run origin (its ID-token audience), not the Cloudflare front door."
  type        = string
  default     = "https://masseuse-trainer-125139120897.us-central1.run.app"
}

variable "capture_bucket" {
  description = "The bucket a leased session's record is written to (TEE_CAPTURE_BUCKET; workload/producer/record.py): the trainer's session-records bucket, in the trainer's project, whose IAM grants this deployment's WIF principals (output capture_writer_principals) objectCreator. The trainer pins the same name in its TEE policy (expectedCaptureBucket) and refuses a slot attesting another; the verifier checks it too (-capture-bucket). \"\" keeps no record and refuses a lease that asks for one."
  type        = string
  default     = "masseuse-ai-prod"

  validation {
    condition     = var.capture_bucket == "" || can(regex("^[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]$", var.capture_bucket))
    error_message = "capture_bucket must be a bucket name or empty."
  }
}

variable "capture_bucket_project_number" {
  description = "The project number holding capture_bucket (the trainer's project), for the VPC Service Controls egress rule that lets the enclave create objects there (vpc-sc.tf). \"\" adds no rule; only needed once the perimeter is enforced."
  type        = string
  default     = ""

  validation {
    condition     = var.capture_bucket_project_number == "" || can(regex("^[0-9]{6,20}$", var.capture_bucket_project_number))
    error_message = "capture_bucket_project_number must be a project number or empty."
  }
}

variable "phone_origins" {
  description = "Page origins the phone signals from (CORS allow-list for the slot's WHIP/WHEP and /attestation, TEE_ALLOWED_ORIGINS). The Cloudflare front door(s); trainer_url is added for the direct-to-Cloud-Run path used during the soak."
  type        = list(string)
  default     = ["https://masseuse.ai", "https://www.masseuse.ai"]
}

variable "any_page_origin" {
  description = "Whether a device page on any site may call the slot's WHIP/WHEP and /attestation (TEE_ALLOWED_ORIGINS gains `*`, answered as `*`). The capability and its sealed requests are the gate either way; false keeps phone_origins as an exact list."
  type        = bool
  default     = true
}

variable "idle_exit_s" {
  description = "How long a slot stays up with no lease after teardown before the enclave exits and the VM powers off (TEE_IDLE_EXIT_S); null keeps the image's 60 s default."
  type        = number
  default     = 20
}

variable "boot_idle_s" {
  description = "How long a freshly booted slot stays up with no lease before the enclave exits and the VM powers off (TEE_BOOT_IDLE_S); null keeps the image's 300 s default."
  type        = number
  default     = 90
}

variable "trainer_invoker_service_accounts" {
  description = "The trainer's runtime service account(s): the only callers of the slot's control routes."
  type        = list(string)
  default     = ["masseuse-trainer@prod-femled-couple-router.iam.gserviceaccount.com"]
}

variable "trainer_service_account" {
  description = "The trainer's runtime service account, the one identity allowed to start and stop a slot VM on demand (trainer-iam.tf). Normally the same account that appears in trainer_invoker_service_accounts."
  type        = string
  default     = "masseuse-trainer@prod-femled-couple-router.iam.gserviceaccount.com"
}

variable "acme_directory_url" {
  description = "Set explicitly to override the default, Google Trust Services production (https://dv.acme-v02.api.pki.goog/directory). The GTS staging directory is https://dv.acme-v02.test-api.pki.goog/directory; the entrypoint mints the EAB from the matching Public CA endpoint (preprod- for staging)."
  type        = string
  default     = ""
}

variable "acme_contact_email" {
  type    = string
  default = "ops@femled.ai"
}

variable "models_tmpfs_gib" {
  description = "The /models tmpfs, in GiB: hf-bf16 (3.0 GB) + detectors (0.25 GB) + artifacts, with headroom. (tee-mount's size= is plain bytes; the launcher refuses a unit suffix.)"
  type        = number
  default     = 8
}

variable "run_tmpfs_gib" {
  description = "The /run/tee tmpfs, in GiB: Caddy's storage, the rendered credential, a session's capture rows."
  type        = number
  default     = 2
}

# ---------------------------------------------------------------------------
# Operators
# ---------------------------------------------------------------------------

variable "operator_members" {
  description = "Who may run Terraform and (debug only) SSH: the VPC-SC ingress access level is built from these. Set in terraform.tfvars (IAM members, e.g. user:... or group:...); never committed."
  type        = list(string)
  default     = []
}

variable "source_models_bucket" {
  description = "The current producer bucket the weights are copied from (README: copy step); informational."
  type        = string
  default     = "prod-femled-couple-router-pose-producer"
}

# ---------------------------------------------------------------------------
# Phase 5: VPC Service Controls (needs an organization; see vpc-sc.tf)
# ---------------------------------------------------------------------------

variable "vpc_sc_enabled" {
  type    = bool
  default = false
}

variable "vpc_sc_dry_run" {
  description = "Apply the perimeter in dry-run mode first and read the audit logs before enforcing."
  type        = bool
  default     = true
}

variable "access_policy_id" {
  description = "The organization's Access Context Manager policy id (accessPolicies/<id>); empty until the project has an organization parent."
  type        = string
  default     = ""
}

# ---------------------------------------------------------------------------
# Slots hosted in other projects (hosted.tf). The values are the
# deployment's: in the git-ignored terraform.tfvars, never in this file.
# ---------------------------------------------------------------------------
variable "external_slot_projects" {
  description = "Projects approved to host released slots that read the weights and the analysis bundle (hosted.tf); empty, none."
  type        = list(string)
  default     = []
}

variable "hosted_slots_pool" {
  description = "Keep the hosted-slots pool and its provider whatever external_slot_projects holds. Set it with the first approval and leave it: a deleted pool or provider keeps its name for 30 days, and the next approval would fail with a 409."
  type        = bool
  default     = false
}

variable "external_slot_service_accounts" {
  description = "The VM accounts those slots run as (modules/slot output vm_service_account): they pull the image and its signature, and the attestation must name one."
  type        = list(string)
  default     = []
}

variable "external_controller_url" {
  description = "The controller the approved projects' slots must attest as TRAINER_URL: where their readings go."
  type        = string
  default     = ""
}

variable "external_controller_service_account" {
  description = "The one identity the approved projects' slots must attest as TRAINER_INVOKER_SERVICE_ACCOUNT."
  type        = string
  default     = ""
}

variable "external_image_digests" {
  description = "Release digests hosted slots may run beyond the fleet's own (a release not yet rolled here); the last is the image hosted deployments are given (hosted_slots.container_image)."
  type        = list(string)
  default     = []

  validation {
    condition     = alltrue([for d in var.external_image_digests : can(regex("^sha256:[0-9a-f]{64}$", d))])
    error_message = "external_image_digests are sha256:<64 hex>."
  }
}
