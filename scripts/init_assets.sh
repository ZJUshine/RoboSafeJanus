#!/usr/bin/env bash
set -eo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CURRENT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

# Helpers
info()  { echo -e "\e[1;32m>>> $*\e[0m"; }
warn()  { echo -e "\e[1;33m>>> $*\e[0m"; }
error() { echo -e "\e[1;31m[ERROR] $*\e[0m"; exit 1; }

# Asset source (ASSET_SOURCE):
#   modelscope (default): private dataset zjushine/RoboSafeJanus-Asset-Preview, which holds the
#       RoboSafeJanus Assets plus the RoboSafeJanus changes (ARX X5 official joint limits,
#       eval layouts, extra objects). Needs `modelscope login --token <token>` first.
#   hf: upstream RoboSafeJanus assets on Hugging Face (without the RoboSafeJanus changes):
#       hf://datasets/RoboSafeJanus-Benchmark/RoboSafeJanus/Assets/
ASSET_SOURCE="${ASSET_SOURCE:-modelscope}"
MS_REPO_ID="${MS_ASSET_REPO_ID:-${MS_REPO_ID:-zjushine/RoboSafeJanus-Asset-Preview}}"
MS_REVISION="${MS_REVISION:-master}"
# Local copy of the dataset, same layout as the repo (Assets/ + ext_assets/); the repo-root
# Assets and ext_assets are symlinks into it. scripts/internal/upload_assets.py uploads it back.
ASSET_ROOT="${ASSET_ROOT:-${CURRENT_DIR}/data/RoboSafeJanus-Asset-Preview}"
# Wrapped objects (GenieSim/ArtVIP/SimReady object.usd, metadata.json) and curobo.yml in that
# dataset hold absolute paths of the machine they were built on; after download they are
# rewritten to ASSET_ROOT. The old prefix is detected from the files themselves; set
# MS_SOURCE_PREFIX only to force a specific one.
MS_SOURCE_PREFIX="${MS_SOURCE_PREFIX:-}"

# Hugging Face dataset repo. The remote Assets folder is stored at repo root:
#   hf://datasets/RoboSafeJanus-Benchmark/RoboSafeJanus/Assets/
HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
HF_REPO_ID="${HF_REPO_ID:-RoboSafeJanus-Benchmark/RoboSafeJanus}"
HF_REVISION="${HF_REVISION:-main}"
HF_REPO_URL="${HF_REPO_URL:-${HF_ENDPOINT%/}/datasets/${HF_REPO_ID}}"

TARGET_DIR="${CURRENT_DIR}/Assets"
EXT_TARGET_DIR="${CURRENT_DIR}/ext_assets"
ASSET_CACHE_DIR="${CURRENT_DIR}/.cache/robosafejanus_assets_repo"
INSTALL_MARKER="${ASSET_CACHE_DIR}/.git/robosafejanus-assets-incomplete"
REQUIRED_ASSET_SUBDIRS=(Robots Object Material Eval_Layout)
UPDATE_ASSETS="false"

usage() {
  cat <<'EOF'
Usage: bash scripts/init_assets.sh [--update]

Options:
  --update    Pull the latest Assets revision even when Assets already exists.
              ASSET_SOURCE=modelscope (default): re-run the resumable ModelScope download
              into ASSET_ROOT and rewrite the baked-in paths again.
              ASSET_SOURCE=hf: fetch into the sparse asset cache
              (.cache/robosafejanus_assets_repo/Assets).
  -h, --help  Show this help.
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --update) UPDATE_ASSETS="true"; shift ;;
    -h|--help) usage; exit 0 ;;
    *) error "Unknown argument: $1" ;;
  esac
done

assets_ready() {
  if [[ ! -d "${TARGET_DIR}" ]]; then
    return 1
  fi

  local subdir
  for subdir in "${REQUIRED_ASSET_SUBDIRS[@]}"; do
    if [[ ! -d "${TARGET_DIR}/${subdir}" ]]; then
      return 1
    fi
  done
}

check_download_tools() {
  if command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)" 2>/dev/null || true
    if conda env list | grep -q "^RoboSafeJanus "; then
      info "Activating conda environment 'RoboSafeJanus'..."
      source "$HOME/miniconda3/bin/activate" RoboSafeJanus 2>/dev/null || conda activate RoboSafeJanus
    fi
  fi

  if [[ "${ASSET_SOURCE}" == "modelscope" ]]; then
    if ! command -v modelscope >/dev/null 2>&1; then
      error "modelscope CLI not found. Run: pip install -U \"modelscope>=1.40\""
    fi
    return 0
  fi

  if ! command -v git >/dev/null 2>&1; then
    error "git not found. Please install git first."
  fi

  if ! git lfs version >/dev/null 2>&1; then
    error "git-lfs not found. Please install git-lfs first."
  fi
}

clone_asset_repo() {
  info "Cloning sparse asset repo into '${ASSET_CACHE_DIR}'..."
  GIT_LFS_SKIP_SMUDGE=1 git clone --depth 1 --sparse "${HF_REPO_URL}" "${ASSET_CACHE_DIR}"
}

archive_asset_cache() {
  local cache_dir="$1"
  local partial_dir="${cache_dir}.partial.$(date +%Y%m%d_%H%M%S)"
  warn "Moving existing asset cache to '${partial_dir}'."
  mv "${cache_dir}" "${partial_dir}"
}

detect_source_prefixes() {
  # Absolute directory prefixes that sit in front of ext_assets/ or Assets/ inside the
  # dataset (e.g. /Users/xuancun/RoboSafeJanus/ or /mnt/.../RoboSafeJanus/). Prints one
  # unique prefix per line, so assets built on different machines are all handled.
  grep -rhoI --include='*.usd' --include='*.usda' --include='*.json' --include='*.yml' --include='*.yaml' \
      -E '/[^"@[:space:]]*/(ext_assets|Assets)/' "$@" 2>/dev/null \
    | sed -E 's#/(ext_assets|Assets)/$##' \
    | sort -u \
    | awk '{ print length, $0 }' | sort -rn | cut -d' ' -f2- || true
  # Longest first: a shorter prefix (repo root) is a prefix of the longer one
  # (repo/data/RoboSafeJanus-Asset-Preview), so rewriting it first would double the path.
}

rewrite_source_prefixes() {
  local new_prefix="$1"
  shift
  local -a prefixes=()
  local prefix

  if [[ -n "${MS_SOURCE_PREFIX}" ]]; then
    prefixes=("${MS_SOURCE_PREFIX%/}/")
  else
    info "Detecting absolute asset paths baked into the dataset..."
    while IFS= read -r prefix; do
      [[ -n "${prefix}" ]] && prefixes+=("${prefix}/")
    done < <(detect_source_prefixes "$@")
  fi

  if [[ ${#prefixes[@]} -eq 0 ]]; then
    info "No absolute asset paths found; nothing to rewrite."
    return 0
  fi

  for prefix in "${prefixes[@]}"; do
    # Idempotent: paths already pointing into the cache are left alone, even when the cache
    # sits under the source prefix.
    if [[ "${prefix}" == "${new_prefix}" ]]; then
      continue
    fi
    info "Rewriting '${prefix}' -> '${new_prefix}' in asset text files..."
    { grep -rlIZ --include='*.usd' --include='*.usda' --include='*.json' --include='*.yml' --include='*.yaml' \
        -F "${prefix}" "$@" || true; } \
      | OLD="${prefix}" NEW="${new_prefix}" xargs -0 -r perl -pi -e \
          'BEGIN { $r = index($ENV{NEW}, $ENV{OLD}) == 0 ? substr($ENV{NEW}, length $ENV{OLD}) : "\0" }
           s/\Q$ENV{OLD}\E(?!\Q$r\E)/$ENV{NEW}/g'
  done
}

download_assets_modelscope() {
  info "ModelScope dataset: ${MS_REPO_ID} (revision=${MS_REVISION})"
  mkdir -p "${ASSET_ROOT}"
  # Assets/ plus ext_assets/ (originals referenced by wrapped objects).
  # Re-running resumes: files already present in --local_dir are skipped.
  if ! modelscope download --dataset "${MS_REPO_ID}" --revision "${MS_REVISION}" \
      --include "Assets/*" "ext_assets/*" --local_dir "${ASSET_ROOT}"; then
    error "ModelScope download failed. The dataset is private: run 'modelscope login --token <token>' with an account that has access, then re-run this script."
  fi

  # Point the baked-in absolute paths at ASSET_ROOT, which has the same Assets/ + ext_assets/
  # layout. The source prefix is detected from the files, so it works for any build machine.
  rewrite_source_prefixes "${ASSET_ROOT}/" "${ASSET_ROOT}/Assets" "${ASSET_ROOT}/ext_assets"
  verify_assets "${ASSET_ROOT}/Assets"
  if [[ "$(readlink -m "${TARGET_DIR}")" != "$(readlink -m "${ASSET_ROOT}/Assets")" ]]; then
    ln -sfnT "${ASSET_ROOT}/Assets" "${TARGET_DIR}"
  fi
  link_ext_assets
}

link_ext_assets() {
  # ext_assets/ (originals of the wrapped objects, integrate/ scripts) next to Assets.
  if [[ ! -d "${ASSET_ROOT}/ext_assets" ]]; then
    return 0
  fi
  if [[ -L "${EXT_TARGET_DIR}" ]]; then
    rm "${EXT_TARGET_DIR}"
  elif [[ -e "${EXT_TARGET_DIR}" ]]; then
    warn "'${EXT_TARGET_DIR}' is a real directory; leaving it alone (assets use ${ASSET_ROOT}/ext_assets)."
    return 0
  fi
  ln -s "${ASSET_ROOT}/ext_assets" "${EXT_TARGET_DIR}"
}

download_assets_hf() {
  info "HF repo: ${HF_REPO_ID} (revision=${HF_REVISION})"
  mkdir -p "$(dirname "${ASSET_CACHE_DIR}")"

  local active_cache="false"
  if [[ -L "${TARGET_DIR}" && "$(readlink -m "${TARGET_DIR}")" == "$(readlink -m "${ASSET_CACHE_DIR}/Assets")" ]]; then
    active_cache="true"
  elif assets_ready; then
    error "'${TARGET_DIR}' is outside the managed cache. Update that directory manually."
  fi

  # Rebuild legacy partial clones only when they are not serving the current Assets link.
  if [[ "${active_cache}" == "false" && -d "${ASSET_CACHE_DIR}/.git" ]] &&
     [[ "$(git -C "${ASSET_CACHE_DIR}" config --get remote.origin.promisor || true)" == "true" ]]; then
    archive_asset_cache "${ASSET_CACHE_DIR}"
  fi

  if [[ ! -d "${ASSET_CACHE_DIR}/.git" ]]; then
    clone_asset_repo
  fi
  info "Fetching Assets revision ${HF_REVISION}..."
  git -C "${ASSET_CACHE_DIR}" fetch --depth 1 "${HF_REPO_URL}" "${HF_REVISION}"
  local revision_commit
  revision_commit="$(git -C "${ASSET_CACHE_DIR}" rev-parse --verify 'FETCH_HEAD^{commit}')"

  # Download before changing the live tree so network failures leave the previous assets usable.
  git -C "${ASSET_CACHE_DIR}" lfs install --local >/dev/null
  git -C "${ASSET_CACHE_DIR}" lfs fetch --include="Assets/**" --exclude="" "${HF_REPO_URL}" "${revision_commit}"

  # HEAD can advance before all files are materialized. Keep the marker through verification.
  touch "${INSTALL_MARKER}"
  GIT_LFS_SKIP_SMUDGE=1 git -C "${ASSET_CACHE_DIR}" sparse-checkout set Assets
  GIT_LFS_SKIP_SMUDGE=1 git -C "${ASSET_CACHE_DIR}" checkout -B "${HF_REVISION}" "${revision_commit}"
  git -C "${ASSET_CACHE_DIR}" lfs checkout 'Assets/**'
  local remaining_pointer
  remaining_pointer="$(git -C "${ASSET_CACHE_DIR}" lfs ls-files --include='Assets/**' --exclude='' |
    awk '$2 == "-" && !found { print; found = 1 }')"
  if [[ -n "${remaining_pointer}" ]]; then
    error "Asset still contains an LFS pointer: ${remaining_pointer}. Retry with --update."
  fi
  verify_assets "${ASSET_CACHE_DIR}/Assets"
  rm -f "${INSTALL_MARKER}"

  if [[ "${active_cache}" == "false" && ( -d "${TARGET_DIR}" || -L "${TARGET_DIR}" ) ]]; then
    local partial_dir="${TARGET_DIR}.partial.$(date +%Y%m%d_%H%M%S)"
    warn "Moving incomplete Assets to '${partial_dir}' before linking the verified cache."
    mv "${TARGET_DIR}" "${partial_dir}"
  fi
  if [[ ! -L "${TARGET_DIR}" && ! -e "${TARGET_DIR}" ]]; then
    ln -s "${ASSET_CACHE_DIR}/Assets" "${TARGET_DIR}"
  fi
}

prepare_modelscope_target() {
  local managed_link="false"
  if [[ -L "${TARGET_DIR}" && "$(readlink -m "${TARGET_DIR}")" == "$(readlink -m "${ASSET_ROOT}/Assets")" ]]; then
    managed_link="true"
  fi

  if [[ "${managed_link}" == "true" ]]; then
    # Assets -> ASSET_ROOT/Assets: download (again) into ASSET_ROOT, keep the link.
    return 0
  fi
  if [[ -L "${TARGET_DIR}" ]]; then
    warn "Keeping existing Assets symlink until the new download is verified."
  elif [[ -d "${TARGET_DIR}" ]]; then
    if assets_ready; then
      error "'${TARGET_DIR}' is a real directory outside ASSET_ROOT (${ASSET_ROOT}). Update that directory manually."
    fi
    local partial_dir="${TARGET_DIR}.partial.$(date +%Y%m%d_%H%M%S)"
    warn "'${TARGET_DIR}' exists but is incomplete."
    warn "Moving incomplete directory to '${partial_dir}' before recreating Assets."
    mv "${TARGET_DIR}" "${partial_dir}"
  fi
}

download_assets() {
  info "Repo root: ${CURRENT_DIR}"
  info "Assets target: ${TARGET_DIR}"
  info "Asset source: ${ASSET_SOURCE}"

  case "${ASSET_SOURCE}" in
    modelscope)
      prepare_modelscope_target
      download_assets_modelscope
      ;;
    # download_assets_hf handles an existing / partial Assets target itself (managed cache + --update).
    hf) download_assets_hf ;;
    *) error "Unknown ASSET_SOURCE='${ASSET_SOURCE}' (expected modelscope or hf)." ;;
  esac
}

verify_assets() {
  local dir="$1"
  if [[ ! -d "${dir}" ]]; then
    error "Expected '${dir}' after download, but it was not created."
  fi

  local subdir
  for subdir in "${REQUIRED_ASSET_SUBDIRS[@]}"; do
    if [[ ! -d "${dir}/${subdir}" ]]; then
      error "Asset subdir '${subdir}' missing under ${dir}; download incomplete."
    fi
  done
}

check_download_tools
if assets_ready && [[ "${UPDATE_ASSETS}" != "true" && ! -e "${INSTALL_MARKER}" ]]; then
  info "Assets already present (pass --update to pull latest Assets)."
else
  mkdir -p "$(dirname "${ASSET_CACHE_DIR}")"
  exec 9>"${ASSET_CACHE_DIR}.lock"
  flock -x 9
  download_assets
fi
verify_assets "${TARGET_DIR}"

info "Assets directory is ready: ${TARGET_DIR}"
