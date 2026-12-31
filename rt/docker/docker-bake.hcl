# VLLM-SM75-RT v0.2.2 Declarative Buildx Bake Configuration (CUDA 12.4 default & CUDA 13.0)
#
# Run from the repository root:
#   docker buildx bake -f rt/docker/docker-bake.hcl cu12   # Default: CUDA 12.4 (Driver >= 550)
#   docker buildx bake -f rt/docker/docker-bake.hcl cu13   # CUDA 13.0 (Driver >= 580)
#   docker buildx bake -f rt/docker/docker-bake.hcl all    # Build all 4 images

variable "VERSION" {
  default = "v0.2.2"
}

variable "MAX_JOBS" {
  default = 8
}

variable "APT_MIRROR" {
  default = ""
}

variable "PIP_INDEX_URL" {
  default = ""
}

variable "PYTORCH_CPU_INDEX_URL" {
  default = "https://download.pytorch.org/whl/cpu"
}

variable "CARGO_REGISTRY_MIRROR" {
  default = ""
}

variable "NPM_REGISTRY" {
  default = "https://registry.npmjs.org"
}

variable "NODE_BASE_URL" {
  default = "https://nodejs.org/dist"
}

variable "ULTRA_ASSET_IMAGE" {
  default = "scratch"
}

group "default" {
  targets = ["standard-cu12", "ultra-cu12"]
}

group "cu12" {
  targets = ["standard-cu12", "ultra-cu12"]
}

group "cu13" {
  targets = ["standard-cu13", "ultra-cu13"]
}

group "all" {
  targets = ["standard-cu12", "ultra-cu12", "standard-cu13", "ultra-cu13"]
}

target "standard-cu12" {
  context    = "."
  dockerfile = "rt/docker/Dockerfile.rt-standard"
  tags       = ["vllm-sm75-rt:${VERSION}-standard"]
  args = {
    AOT_BASE_IMAGE        = "nvidia/cuda:12.4.1-devel-ubuntu22.04"
    VERSION_TAG           = "${VERSION}-standard"
    MAX_JOBS              = "${MAX_JOBS}"
    APT_MIRROR            = APT_MIRROR
    PIP_INDEX_URL         = PIP_INDEX_URL
    PYTORCH_CPU_INDEX_URL = PYTORCH_CPU_INDEX_URL
    CARGO_REGISTRY_MIRROR = CARGO_REGISTRY_MIRROR
  }
}

target "ultra-cu12" {
  context    = "."
  dockerfile = "rt/docker/Dockerfile.rt-ultra"
  tags       = ["vllm-sm75-rt:${VERSION}-ultra"]
  contexts = {
    "vllm-sm75-rt:${VERSION}-standard" = "target:standard-cu12"
  }
  args = {
    BASE_STANDARD_IMAGE = "vllm-sm75-rt:${VERSION}-standard"
    VERSION_TAG         = "${VERSION}-ultra"
    ULTRA_ASSET_IMAGE   = ULTRA_ASSET_IMAGE
    MAX_JOBS            = "${MAX_JOBS}"
    APT_MIRROR            = APT_MIRROR
    PIP_INDEX_URL         = PIP_INDEX_URL
    CARGO_REGISTRY_MIRROR = CARGO_REGISTRY_MIRROR
    NPM_REGISTRY          = NPM_REGISTRY
    NODE_BASE_URL         = NODE_BASE_URL
  }
}

target "standard-cu13" {
  context    = "."
  dockerfile = "rt/docker/Dockerfile.rt-standard"
  tags       = ["vllm-sm75-rt:${VERSION}-cu13-standard"]
  args = {
    AOT_BASE_IMAGE        = "nvidia/cuda:13.0.0-devel-ubuntu24.04"
    VERSION_TAG           = "${VERSION}-cu13-standard"
    MAX_JOBS              = "${MAX_JOBS}"
    APT_MIRROR            = APT_MIRROR
    PIP_INDEX_URL         = PIP_INDEX_URL
    PYTORCH_CPU_INDEX_URL = PYTORCH_CPU_INDEX_URL
    CARGO_REGISTRY_MIRROR = CARGO_REGISTRY_MIRROR
  }
}

target "ultra-cu13" {
  context    = "."
  dockerfile = "rt/docker/Dockerfile.rt-ultra"
  tags       = ["vllm-sm75-rt:${VERSION}-cu13-ultra"]
  contexts = {
    "vllm-sm75-rt:${VERSION}-cu13-standard" = "target:standard-cu13"
  }
  args = {
    BASE_STANDARD_IMAGE = "vllm-sm75-rt:${VERSION}-cu13-standard"
    VERSION_TAG         = "${VERSION}-cu13-ultra"
    ULTRA_ASSET_IMAGE   = ULTRA_ASSET_IMAGE
    MAX_JOBS            = "${MAX_JOBS}"
    APT_MIRROR            = APT_MIRROR
    PIP_INDEX_URL         = PIP_INDEX_URL
    CARGO_REGISTRY_MIRROR = CARGO_REGISTRY_MIRROR
    NPM_REGISTRY          = NPM_REGISTRY
    NODE_BASE_URL         = NODE_BASE_URL
  }
}
