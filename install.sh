#!/usr/bin/env bash
# Pico one-command installer for Linux and macOS.
# Usage: curl -fsSL https://raw.githubusercontent.com/Prathamesh-exe/pico/main/install.sh | bash
set -euo pipefail

REPO="${PICO_REPOSITORY:-Prathamesh-exe/pico}"
VERSION="${PICO_VERSION:-}"
CHANNEL="${PICO_CHANNEL:-stable}"
INSTALL_ROOT="${PICO_INSTALL_ROOT:-$HOME/.local/share/pico}"
BIN_DIR="${PICO_BIN_DIR:-$HOME/.local/bin}"
API_BASE="${PICO_API_BASE:-https://api.github.com}"
RELEASE_BASE_URL="${PICO_RELEASE_BASE_URL:-https://github.com/$REPO/releases/download}"
PLATFORM_OVERRIDE="${PICO_PLATFORM_OVERRIDE:-}"
SHELL_RC_OVERRIDE="${PICO_SHELL_RC:-}"
PYTHON_BIN="${PICO_PYTHON:-}"

SHELL_BLOCK_START="# >>> pico installer >>>"
SHELL_BLOCK_END="# <<< pico installer <<<"
LAUNCHER_MARKER="# pico managed launcher"
APP_DIR="$INSTALL_ROOT/application"
INFO_FILE="$INSTALL_ROOT/install.json"
LAUNCHER="$BIN_DIR/pico"
TMP_DIR=""
STAGE_DIR=""
BACKUP_APP=""
MOVED_OLD=0
MOVED_NEW=0
INFO_EXISTED=0
INFO_TOUCHED=0
RC_FILES_MODIFIED=()
RC_FILES_ADDED=()

info() { printf 'pico installer: %s\n' "$*"; }
warn() { printf 'pico installer: warning: %s\n' "$*" >&2; }
fail() { printf 'pico installer: error: %s\n' "$*" >&2; exit 1; }

cleanup() {
    local status=$?
    if [ "$status" -ne 0 ]; then
        rollback_changes >/dev/null 2>&1 || true
    fi
    if [ -n "$TMP_DIR" ] && [ -d "$TMP_DIR" ]; then
        rm -rf "$TMP_DIR" || true
    fi
    if [ -n "$STAGE_DIR" ] && [ -d "$STAGE_DIR" ]; then
        rm -rf "$STAGE_DIR" || true
    fi
}
trap cleanup EXIT

detect_os() {
    local system
    system="$(uname -s 2>/dev/null || true)"
    case "$system" in
        Linux*) echo "linux" ;;
        Darwin*) echo "darwin" ;;
        *) fail "Unsupported operating system '${system:-unknown}'. Pico install.sh supports Linux and macOS." ;;
    esac
}

detect_arch() {
    local machine
    machine="$(uname -m 2>/dev/null || true)"
    case "$machine" in
        x86_64|amd64|x64) echo "x86_64" ;;
        arm64|aarch64|armv8*) echo "arm64" ;;
        *) fail "Unsupported CPU architecture '${machine:-unknown}'. Supported: x86_64, arm64/aarch64." ;;
    esac
}

resolve_platform() {
    if [ -n "$PLATFORM_OVERRIDE" ]; then
        case "$PLATFORM_OVERRIDE" in
            linux-x86_64|linux-arm64|darwin-x86_64|darwin-arm64) echo "$PLATFORM_OVERRIDE" ;;
            *) fail "Unsupported PICO_PLATFORM_OVERRIDE '$PLATFORM_OVERRIDE'." ;;
        esac
        return
    fi
    echo "$(detect_os)-$(detect_arch)"
}

find_python() {
    if [ -n "$PYTHON_BIN" ]; then
        command -v "$PYTHON_BIN" >/dev/null 2>&1 || fail "PICO_PYTHON '$PYTHON_BIN' was not found."
        command -v "$PYTHON_BIN"
        return
    fi
    if command -v python3 >/dev/null 2>&1; then
        command -v python3
        return
    fi
    if command -v python >/dev/null 2>&1; then
        command -v python
        return
    fi
    fail "Python 3.10 or newer is required but was not found. Install Python 3.10+ and rerun this installer."
}

check_dependencies() {
    PYTHON_BIN="$(find_python)"
    if ! "$PYTHON_BIN" -c 'import sys; raise SystemExit(0 if sys.version_info >= (3, 10) else 1)' >/dev/null 2>&1; then
        fail "Pico requires Python 3.10 or newer. Found: $("$PYTHON_BIN" --version 2>&1 || echo unknown)."
    fi
    command -v curl >/dev/null 2>&1 || fail "curl is required by the installer."
    command -v mktemp >/dev/null 2>&1 || fail "mktemp is required by the installer."
}

resolve_version_and_tag() {
    if [ -n "$VERSION" ]; then
        VERSION="${VERSION#v}"
        if ! printf '%s' "$VERSION" | grep -Eq '^[0-9]+\.[0-9]+\.[0-9]+(-[0-9A-Za-z.-]+)?$'; then
            fail "PICO_VERSION must be a semantic version like 0.2.0 or 0.2.0-beta.1."
        fi
        TAG="v$VERSION"
        return
    fi
    local release_file="$TMP_DIR/release.json"
    local url
    if [ "$CHANNEL" = "beta" ]; then
        url="$API_BASE/repos/$REPO/releases?per_page=30"
    elif [ "$CHANNEL" = "stable" ]; then
        url="$API_BASE/repos/$REPO/releases/latest"
    else
        fail "PICO_CHANNEL must be 'stable' or 'beta'."
    fi
    if ! curl -fsSL --connect-timeout 10 --retry 3 -H "Accept: application/vnd.github+json" -H "User-Agent: pico-installer" -o "$release_file" "$url"; then
        fail "Could not fetch release information from GitHub ($url)."
    fi
    local parsed
    if ! parsed="$("$PYTHON_BIN" - "$release_file" "$CHANNEL" <<'PY'
import json, sys
path, channel = sys.argv[1], sys.argv[2]
try:
    data = json.load(open(path, encoding="utf-8"))
except Exception as exc:
    print(f"invalid GitHub release JSON: {exc}", file=sys.stderr)
    raise SystemExit(1)
if isinstance(data, list):
    candidates = [item for item in data if isinstance(item, dict) and not item.get("draft")]
    if channel == "beta":
        candidates = [item for item in candidates]
    else:
        candidates = [item for item in candidates if not item.get("prerelease")]
    data = candidates[0] if candidates else None
if not isinstance(data, dict) or not isinstance(data.get("tag_name"), str):
    print("no matching release was found", file=sys.stderr)
    raise SystemExit(1)
tag = data["tag_name"].strip()
version = tag[1:] if tag[:1] in {"v", "V"} else tag
print(f"{tag}\n{version}")
PY
)"; then
        fail "Could not determine the latest PICO release from GitHub."
    fi
    TAG="$(printf '%s\n' "$parsed" | sed -n '1p')"
    VERSION="$(printf '%s\n' "$parsed" | sed -n '2p')"
    [ -n "$TAG" ] && [ -n "$VERSION" ] || fail "GitHub release metadata did not contain a tag."
}

fetch_file() {
    local url="$1" destination="$2" label="$3"
    if ! curl -fsSL --connect-timeout 10 --retry 3 -H "User-Agent: pico-installer" -o "$destination" "$url"; then
        fail "Could not download $label from $url."
    fi
}

verify_checksum() {
    local checksum_file="$1" archive="$2" asset_name="$3"
    local expected
    if ! expected="$("$PYTHON_BIN" - "$checksum_file" "$asset_name" <<'PY'
import sys
path, target = sys.argv[1], sys.argv[2]
try:
    lines = open(path, encoding="utf-8").read().splitlines()
except OSError as exc:
    print(f"could not read checksums: {exc}", file=sys.stderr)
    raise SystemExit(1)
for line in lines:
    parts = line.strip().split(None, 1)
    if len(parts) != 2:
        continue
    digest, name = parts[0].lower(), parts[1].strip().lstrip("*")
    if name == target:
        print(digest)
        raise SystemExit(0)
print(f"checksums file has no entry for {target}", file=sys.stderr)
raise SystemExit(1)
PY
)"; then
        fail "Could not find a checksum for $asset_name."
    fi
    if ! "$PYTHON_BIN" - "$archive" "$expected" <<'PY'
import hashlib, sys
path, expected = sys.argv[1], sys.argv[2].strip().lower()
digest = hashlib.sha256()
with open(path, "rb") as handle:
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
actual = digest.hexdigest()
if actual != expected:
    print(f"checksum mismatch for {path}: expected {expected}, got {actual}", file=sys.stderr)
    raise SystemExit(1)
PY
    then
        fail "Checksum verification failed for $asset_name. Installation aborted."
    fi
}

extract_archive() {
    local archive="$1" destination="$2"
    mkdir -p "$destination"
    if ! "$PYTHON_BIN" - "$archive" "$destination" <<'PY'
import os, pathlib, re, shutil, sys, tarfile
archive, destination = sys.argv[1], pathlib.Path(sys.argv[2])
dest = destination.resolve()

def validate_path(raw, label):
    name = raw.replace("\\", "/")
    if name.startswith("/") or re.match(r"^[A-Za-z]:", name):
        raise ValueError(f"unsafe absolute path: {label!r}")
    if any(part in {"..", ""} for part in pathlib.PurePosixPath(name).parts):
        raise ValueError(f"unsafe path: {label!r}")
    target = (dest / name).resolve()
    try:
        target.relative_to(dest)
    except ValueError:
        raise ValueError(f"path escapes extraction directory: {label!r}")

try:
    with tarfile.open(archive, "r:gz") as tar:
        members = tar.getmembers()
        if not members:
            raise ValueError("archive is empty")
        for member in members:
            validate_path(member.name, member.name)
            if member.islnk():
                validate_path(member.linkname, member.linkname)
            elif not (member.isfile() or member.isdir()):
                raise ValueError(f"unsupported archive entry type: {member.name!r}")
        for member in members:
            target = dest / member.name.replace("\\", "/")
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                target.parent.mkdir(parents=True, exist_ok=True)
                source = tar.extractfile(member)
                if source is None:
                    raise ValueError(f"could not read archive entry: {member.name!r}")
                with source, target.open("wb") as handle:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        handle.write(chunk)
                try:
                    os.chmod(target, (member.mode & 0o777) or 0o644)
                except OSError:
                    pass
        for member in members:
            if not member.islnk():
                continue
            source = dest / member.linkname.replace("\\", "/")
            if not source.is_file():
                raise ValueError(f"hard link target is missing: {member.linkname!r}")
            target = dest / member.name.replace("\\", "/")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            try:
                os.chmod(target, (member.mode & 0o777) or 0o644)
            except OSError:
                pass
except Exception as exc:
    print(f"could not extract update archive: {exc}", file=sys.stderr)
    raise SystemExit(1)
PY
    then
        fail "Could not extract the downloaded PICO archive safely."
    fi
}

find_bundle_root() {
    local extract_dir="$1" candidate
    if [ -f "$extract_dir/pico.py" ] && [ -d "$extract_dir/pico_core" ]; then
        echo "$extract_dir"
        return
    fi
    candidate=""
    for entry in "$extract_dir"/*; do
        if [ -d "$entry" ] && [ -f "$entry/pico.py" ] && [ -d "$entry/pico_core" ]; then
            if [ -n "$candidate" ]; then
                fail "Downloaded archive contains multiple application bundles."
            fi
            candidate="$entry"
        fi
    done
    [ -n "$candidate" ] || fail "Downloaded archive is not a valid PICO application bundle."
    echo "$candidate"
}

py_quote() {
    "$PYTHON_BIN" -c 'import shlex, sys; print(shlex.quote(sys.argv[1]))' "$1"
}

write_install_info() {
    local shell_rc_list=("$@")
    local temp_info="$TMP_DIR/install.json"
    "$PYTHON_BIN" - "$temp_info" "$VERSION" "$INSTALL_ROOT" "$APP_DIR" "$LAUNCHER" "$BIN_DIR" "$PLATFORM" "$PYTHON_BIN" "$CHANNEL" "${shell_rc_list[@]+"${shell_rc_list[@]}"}" <<'PY'
import json, sys
from datetime import datetime, timezone
dest, version, root, app, launcher, bindir, platform, python, channel, *rc_files = sys.argv[1:]
data = {
    "method": "standalone",
    "version": version,
    "install_root": root,
    "application_dir": app,
    "launcher": launcher,
    "bin_dir": bindir,
    "platform": platform,
    "python": python,
    "channel": channel,
    "installed_at": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
    "shell_rc_files": rc_files,
}
with open(dest, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(data, handle, indent=2, ensure_ascii=False)
    handle.write("\n")
PY
    mv -f "$temp_info" "$INFO_FILE"
}

write_launcher() {
    local root_q bin_q tmp_launcher
    root_q="$(py_quote "$INSTALL_ROOT")"
    tmp_launcher="$BIN_DIR/.pico.launcher.$$"
    cat > "$tmp_launcher" <<EOF
#!/bin/sh
$LAUNCHER_MARKER
PICO_INSTALL_ROOT=$root_q
PICO_APP_DIR="\$PICO_INSTALL_ROOT/application"
if [ -n "\${PICO_PYTHON:-}" ]; then
  PY="\$PICO_PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PY="python3"
elif command -v python >/dev/null 2>&1; then
  PY="python"
else
  echo "pico: Python 3.10+ is required but was not found in PATH." >&2
  exit 127
fi
export PICO_INSTALL_ROOT
if [ -n "\${PYTHONPATH:-}" ]; then
  PYTHONPATH="\$PICO_APP_DIR/vendor:\$PICO_APP_DIR:\$PYTHONPATH"
else
  PYTHONPATH="\$PICO_APP_DIR/vendor:\$PICO_APP_DIR"
fi
export PYTHONPATH
exec "\$PY" "\$PICO_APP_DIR/pico.py" "\$@"
EOF
    chmod 755 "$tmp_launcher"
    mv -f "$tmp_launcher" "$LAUNCHER"
}

path_contains_bin_dir() {
    case ":$PATH:" in
        *":$BIN_DIR:"*) return 0 ;;
        *) return 1 ;;
    esac
}

target_shell_rc() {
    if [ -n "$SHELL_RC_OVERRIDE" ]; then
        echo "$SHELL_RC_OVERRIDE"
        return
    fi
    local shell_name
    shell_name="$(basename "${SHELL:-}")"
    case "$shell_name" in
        zsh|zsh.exe) echo "$HOME/.zshrc" ;;
        bash|bash.exe)
            if [ "$1" = "darwin" ]; then
                echo "$HOME/.bash_profile"
            else
                echo "$HOME/.bashrc"
            fi
            ;;
        *) echo "$HOME/.profile" ;;
    esac
}

configure_path() {
    if path_contains_bin_dir; then
        info "PATH already includes $BIN_DIR."
        return 0
    fi
    local rc_file block temp_rc quoted
    rc_file="$(target_shell_rc "$PLATFORM")"
    mkdir -p "$(dirname "$rc_file")"
    if [ -f "$rc_file" ] && grep -Fq "$SHELL_BLOCK_START" "$rc_file"; then
        RC_FILES_MODIFIED+=("$rc_file")
        info "Pico PATH entry already present in $rc_file."
        return 0
    fi
    quoted="$(py_quote "$BIN_DIR")"
    block="$SHELL_BLOCK_START
PICO_BIN_DIR=$quoted
case \":\$PATH:\" in
  *\":\$PICO_BIN_DIR:\"*) ;;
  *) export PATH=\"\$PICO_BIN_DIR:\$PATH\" ;;
esac
unset PICO_BIN_DIR
$SHELL_BLOCK_END
"
    temp_rc="$TMP_DIR/$(basename "$rc_file").new"
    if [ -f "$rc_file" ]; then
        cp "$rc_file" "$temp_rc"
        if [ -s "$temp_rc" ] && [ "$(tail -c 1 "$temp_rc" | wc -l)" -eq 0 ]; then
            printf '\n' >> "$temp_rc"
        fi
    else
        : > "$temp_rc"
    fi
    printf '%s\n' "$block" >> "$temp_rc"
    if ! mv -f "$temp_rc" "$rc_file"; then
        fail "Could not update shell configuration $rc_file."
    fi
    RC_FILES_MODIFIED+=("$rc_file")
    RC_FILES_ADDED+=("$rc_file")
    info "Added $BIN_DIR to PATH in $rc_file."
}

remove_rc_blocks_added() {
    local rc_file
    for rc_file in "${RC_FILES_ADDED[@]+"${RC_FILES_ADDED[@]}"}"; do
        if [ -f "$rc_file" ]; then
            "$PYTHON_BIN" - "$rc_file" "$SHELL_BLOCK_START" "$SHELL_BLOCK_END" <<'PY' || true
import pathlib, sys
path = pathlib.Path(sys.argv[1]); start, end = sys.argv[2], sys.argv[3]
try:
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
except OSError:
    raise SystemExit(0)
out, i, changed = [], 0, False
while i < len(lines):
    if lines[i].strip() == start:
        for j in range(i + 1, len(lines)):
            if lines[j].strip() == end:
                i = j + 1
                changed = True
                break
        else:
            out.append(lines[i]); i += 1
            continue
        continue
    out.append(lines[i]); i += 1
if changed:
    tmp = path.with_name(path.name + ".pico-rollback")
    tmp.write_text("".join(out), encoding="utf-8", newline="")
    tmp.replace(path)
PY
        fi
    done
}

rollback_changes() {
    set +e
    local status=0
    if [ "$MOVED_NEW" -eq 1 ] && [ -d "$APP_DIR" ]; then
        rm -rf "$APP_DIR"
    fi
    if [ "$MOVED_OLD" -eq 1 ] && [ -n "$BACKUP_APP" ] && [ -d "$BACKUP_APP" ]; then
        mv "$BACKUP_APP" "$APP_DIR"
        MOVED_OLD=0
    fi
    if [ -f "$TMP_DIR/install.json.bak" ]; then
        cp "$TMP_DIR/install.json.bak" "$INFO_FILE" 2>/dev/null
    elif [ "${INFO_TOUCHED:-0}" -eq 1 ] && [ "${INFO_EXISTED:-0}" -eq 0 ]; then
        rm -f "$INFO_FILE" 2>/dev/null
    fi
    if [ -f "$TMP_DIR/launcher.bak" ]; then
        cp "$TMP_DIR/launcher.bak" "$LAUNCHER" 2>/dev/null
        chmod 755 "$LAUNCHER" 2>/dev/null
    elif [ "$MOVED_NEW" -eq 1 ] && [ -f "$LAUNCHER" ] && grep -Fq "$LAUNCHER_MARKER" "$LAUNCHER" 2>/dev/null; then
        rm -f "$LAUNCHER" 2>/dev/null
    fi
    remove_rc_blocks_added
    set -e
    return "$status"
}

install_pico() {
    local platform="$PLATFORM"
    local asset_name="pico-${VERSION}-${platform}.tar.gz"
    local release_url="${RELEASE_BASE_URL%/}/${TAG}"
    info "Installing Pico ${VERSION} (${platform}) into ${INSTALL_ROOT}"
    mkdir -p "$INSTALL_ROOT" "$BIN_DIR"
    INSTALL_ROOT="$(cd "$INSTALL_ROOT" && pwd -P)"
    BIN_DIR="$(cd "$BIN_DIR" && pwd -P)"
    APP_DIR="$INSTALL_ROOT/application"
    INFO_FILE="$INSTALL_ROOT/install.json"
    LAUNCHER="$BIN_DIR/pico"

    # Refuse to overwrite an unrelated executable named pico.
    if [ -e "$LAUNCHER" ] && [ ! -L "$LAUNCHER" ] && ! grep -Fq "$LAUNCHER_MARKER" "$LAUNCHER" 2>/dev/null; then
        fail "An existing non-PICO executable already exists at $LAUNCHER. Remove or move it and rerun the installer."
    fi
    if [ -L "$LAUNCHER" ]; then
        fail "Refusing to overwrite symbolic link at $LAUNCHER. Remove it and rerun the installer."
    fi

    mkdir -p "$TMP_DIR"
    local checksums_path="$TMP_DIR/checksums.txt"
    local archive_path="$TMP_DIR/$asset_name"
    fetch_file "$release_url/$asset_name" "$archive_path" "$asset_name"
    fetch_file "$release_url/checksums.txt" "$checksums_path" "checksums.txt"
    verify_checksum "$checksums_path" "$archive_path" "$asset_name"

    local extract_dir="$TMP_DIR/extracted"
    extract_archive "$archive_path" "$extract_dir"
    local bundle_root
    bundle_root="$(find_bundle_root "$extract_dir")"
    if [ ! -d "$bundle_root/vendor" ]; then
        fail "Downloaded PICO archive is missing bundled dependencies (vendor/)."
    fi
    STAGE_DIR="$INSTALL_ROOT/.install-staging-$$-$RANDOM"
    cp -R "$bundle_root" "$STAGE_DIR"
    local staged_version
    if ! staged_version="$(PYTHONPATH="$STAGE_DIR/vendor:$STAGE_DIR" "$PYTHON_BIN" "$STAGE_DIR/pico.py" --version 2>&1)"; then
        fail "The downloaded PICO bundle failed its startup verification: $staged_version"
    fi
    case "$staged_version" in
        *"pico ${VERSION}"*) ;;
        *) fail "Downloaded bundle reported '${staged_version}' instead of Pico ${VERSION}." ;;
    esac
    info "Verified downloaded archive and staged Pico ${VERSION}."

    if [ -f "$INFO_FILE" ]; then
        cp "$INFO_FILE" "$TMP_DIR/install.json.bak"
        INFO_EXISTED=1
    fi
    if [ -f "$LAUNCHER" ]; then cp "$LAUNCHER" "$TMP_DIR/launcher.bak"; fi

    BACKUP_APP="$INSTALL_ROOT/.application.backup-$$-$RANDOM"
    if [ -d "$APP_DIR" ]; then
        mv "$APP_DIR" "$BACKUP_APP"
        MOVED_OLD=1
    fi
    mv "$STAGE_DIR" "$APP_DIR"
    STAGE_DIR=""
    MOVED_NEW=1

    if ! write_launcher; then
        fail "Could not create the launcher at $LAUNCHER."
    fi
    if ! install_output="$("$LAUNCHER" --version 2>&1)"; then
        fail "Launcher verification failed: $install_output"
    fi
    case "$install_output" in
        *"pico ${VERSION}"*) ;;
        *) fail "Launcher verification reported '${install_output}' instead of Pico ${VERSION}." ;;
    esac

    configure_path
    INFO_TOUCHED=1
    write_install_info "${RC_FILES_MODIFIED[@]+"${RC_FILES_MODIFIED[@]}"}"

    if ! final_output="$("$LAUNCHER" --version 2>&1)"; then
        fail "Installed executable failed verification: $final_output"
    fi
    case "$final_output" in
        *"pico ${VERSION}"*) ;;
        *) fail "Installed executable reported '${final_output}' instead of Pico ${VERSION}." ;;
    esac

    if [ -n "$BACKUP_APP" ] && [ -d "$BACKUP_APP" ]; then
        rm -rf "$BACKUP_APP" || true
    fi
    MOVED_OLD=0
    MOVED_NEW=0

    info "Success: Pico ${VERSION} installed."
    info "Application: $APP_DIR"
    info "Executable:  $LAUNCHER"
    info "Verified:    $final_output"
    if path_contains_bin_dir; then
        if command -v pico >/dev/null 2>&1; then
            info "Verified command resolution: $(command -v pico)"
        else
            info "Run 'command -v pico' to confirm resolution in your current shell."
        fi
    else
        info "Reload your shell or open a new terminal, then verify with:"
        info "  command -v pico && pico --version"
    fi
}

main() {
    check_dependencies
    PLATFORM="$(resolve_platform)"
    TMP_DIR="$(mktemp -d "${TMPDIR:-/tmp}/pico-install.XXXXXX")"
    info "Detected platform: $PLATFORM"
    resolve_version_and_tag
    install_pico
}

main "$@"
