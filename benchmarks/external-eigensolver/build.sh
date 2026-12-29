#!/usr/bin/env bash
# Build the external ScaLAPACK comparison driver at pinned versions.
#
# This script is independent of the Cargo workspace. It never links ScaLAPACK
# or LAPACK into dlinalg and does not run any measurement.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

SCALAPACK_VERSION="2.2.0"
SCALAPACK_URL="https://github.com/Reference-ScaLAPACK/scalapack/archive/refs/tags/v2.2.0.tar.gz"
SCALAPACK_SHA256="8862fc9673acf5f87a474aaa71cd74ae27e9bbeee475dbd7292cec5b8bcbdcf3"
LAPACK_VERSION="3.12.0"
LAPACK_URL="https://github.com/Reference-LAPACK/lapack/archive/refs/tags/v3.12.0.tar.gz"
LAPACK_SHA256="eac9570f8e0ad6f30ce4b963f4f033f0f643e7c3912fc9ee6cd99120675ad48b"

PREFIX="${HOME}/work/dlinalg-external-eigensolver/prefix"
BACKEND="scalapack"
USE_SYSTEM=0
DRY_RUN=0
FORCE=0
JOBS="$(nproc 2>/dev/null || echo 2)"
MPICC="${MPICC:-mpicc}"
MPIF90="${MPIF90:-mpif90}"
# ScaLAPACK's CMake passes the compiler to a subproject working directory, so a
# bare command name would be resolved relative to that directory.
if command -v "$MPICC" >/dev/null 2>&1; then MPICC="$(command -v "$MPICC")"; fi
if command -v "$MPIF90" >/dev/null 2>&1; then MPIF90="$(command -v "$MPIF90")"; fi

usage() {
    cat <<EOF
Usage: build.sh [OPTIONS]

Detect an existing ScaLAPACK installation or build ScaLAPACK ${SCALAPACK_VERSION}
and LAPACK ${LAPACK_VERSION} from their pinned tarballs, then compile the
external comparison driver into the prefix.

Options:
  --prefix DIR     Install/build prefix (default: ${PREFIX})
  --backend NAME   External backend (only scalapack)
  --system         Use a detected system ScaLAPACK instead of building
  --force          Rebuild even if the prefix already contains the driver
  --jobs N         Parallel build jobs (default: ${JOBS})
  --dry-run        Print detection and planned commands without building
  -h, --help       Print this message

Environment overrides for --system:
  SCALAPACK_LIBS, LAPACK_LIBS, BLAS_LIBS, MPICC, MPIF90
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --prefix)
            [[ $# -ge 2 ]] || { echo "error: --prefix needs a value" >&2; exit 2; }
            PREFIX="$2"; shift 2 ;;
        --backend)
            [[ $# -ge 2 ]] || { echo "error: --backend needs a value" >&2; exit 2; }
            BACKEND="$2"; shift 2 ;;
        --system)
            USE_SYSTEM=1; shift ;;
        --force)
            FORCE=1; shift ;;
        --jobs)
            [[ $# -ge 2 ]] || { echo "error: --jobs needs a value" >&2; exit 2; }
            JOBS="$2"; shift 2 ;;
        --dry-run)
            DRY_RUN=1; shift ;;
        -h|--help)
            usage; exit 0 ;;
        *)
            echo "error: unknown argument '$1'" >&2; usage >&2; exit 2 ;;
    esac
done

if [[ "$BACKEND" != "scalapack" ]]; then
    echo "error: unsupported --backend '$BACKEND' (only scalapack)" >&2
    exit 2
fi

SRC_DIR="${PREFIX}/src"
BUILD_DIR="${PREFIX}/build"
LIB_DIR="${PREFIX}/lib"
BIN_DIR="${PREFIX}/bin"
INFO_HEADER="${BUILD_DIR}/build-info.h"
INFO_JSON="${PREFIX}/build-info.json"
DRIVER="${BIN_DIR}/dlinalg-external-scalapack"

# --- detection ---------------------------------------------------------------
detect_system_scalapack() {
    local version="" libs="" found=0
    if command -v pkg-config >/dev/null 2>&1 && pkg-config --exists scalapack 2>/dev/null; then
        version="$(pkg-config --modversion scalapack 2>/dev/null || true)"
        libs="$(pkg-config --libs scalapack 2>/dev/null || true)"
        found=1
    fi
    if [[ $found -eq 0 ]] && command -v ldconfig >/dev/null 2>&1; then
        if ldconfig -p 2>/dev/null | grep -q 'libscalapack'; then
            found=1
            libs="-lscalapack"
        fi
    fi
    if [[ $found -eq 0 ]]; then
        for candidate in /usr/lib/libscalapack.so /usr/lib/x86_64-linux-gnu/libscalapack.so \
                         /usr/local/lib/libscalapack.so; do
            if [[ -e "$candidate" ]]; then
                found=1
                libs="-lscalapack"
                break
            fi
        done
    fi
    if [[ $found -eq 0 && -n "${SCALAPACK_LIBS:-}" ]]; then
        found=1
        libs="$SCALAPACK_LIBS"
    fi
    if [[ $found -eq 0 ]]; then
        echo "system scalapack: not found"
        return 1
    fi
    if [[ -z "$version" ]]; then
        if command -v dpkg-query >/dev/null 2>&1; then
            version="$(dpkg-query -W -f='${Version}' 'libscalapack*' 2>/dev/null | head -n1 || true)"
        fi
    fi
    [[ -n "$version" ]] || version="system (version unknown)"
    DETECTED_SCALAPACK_VERSION="$version"
    DETECTED_SCALAPACK_LIBS="${libs:--lscalapack}"
    DETECTED_SCALAPACK_LIBRARY="${DETECTED_SCALAPACK_LIBS}"
    echo "system scalapack: found (version ${DETECTED_SCALAPACK_VERSION}, libs ${DETECTED_SCALAPACK_LIBS})"
    return 0
}

detect_tool_version() {
    local package="$1" fallback="$2"
    local version=""
    if command -v pkg-config >/dev/null 2>&1; then
        version="$(pkg-config --modversion "$package" 2>/dev/null || true)"
    fi
    if [[ -z "$version" ]] && command -v dpkg-query >/dev/null 2>&1; then
        version="$(dpkg-query -W -f='${Version}' "$package" 2>/dev/null || true)"
    fi
    [[ -n "$version" ]] || version="$fallback"
    printf '%s' "$version"
}

compiler_version() {
    local compiler="$1"
    if command -v "$compiler" >/dev/null 2>&1; then
        "$compiler" --version 2>/dev/null | head -n1 || echo "unknown"
    else
        echo "unknown"
    fi
}

echo "prefix: ${PREFIX}"
echo "backend: ${BACKEND}"
echo "pinned scalapack: ${SCALAPACK_VERSION} (${SCALAPACK_URL})"
echo "pinned lapack:    ${LAPACK_VERSION} (${LAPACK_URL})"
echo "mpicc:  ${MPICC} ($(compiler_version "$MPICC"))"
FC_VERSION_PROBE="$(compiler_version "$MPIF90")"
echo "mpif90: ${MPIF90} (${FC_VERSION_PROBE})"
FORTRAN_FLAGS="-O2 -fPIC"
if [[ "$FC_VERSION_PROBE" == *"GNU Fortran"* || "$FC_VERSION_PROBE" == *"gfortran"* ]]; then
    # ScaLAPACK 2.2.0 passes rank-mismatched actual arguments that GCC 10+
    # rejects by default.
    FORTRAN_FLAGS="$FORTRAN_FLAGS -fallow-argument-mismatch"
fi

SYSTEM_FOUND=0
if detect_system_scalapack; then
    SYSTEM_FOUND=1
fi

if [[ $USE_SYSTEM -eq 1 ]]; then
    if [[ $SYSTEM_FOUND -eq 0 && -z "${SCALAPACK_LIBS:-}" ]]; then
        if [[ $DRY_RUN -eq 1 ]]; then
            echo "dry-run: --system requested but no system ScaLAPACK was detected"
        else
            echo "error: --system requested but no system ScaLAPACK was detected" >&2
            exit 1
        fi
    fi
    SCALAPACK_VERSION_RECORDED="${DETECTED_SCALAPACK_VERSION:-system (version unknown)}"
    SCALAPACK_LIBRARY_RECORDED="${DETECTED_SCALAPACK_LIBS:-${SCALAPACK_LIBS:--lscalapack}}"
    LAPACK_VERSION_RECORDED="$(detect_tool_version lapack system)"
    BLAS_VERSION_RECORDED="$(detect_tool_version blas system)"
    LINK_LIBS="${SCALAPACK_LIBRARY_RECORDED} ${LAPACK_LIBS:--llapack} ${BLAS_LIBS:--lblas}"
else
    SCALAPACK_VERSION_RECORDED="$SCALAPACK_VERSION"
    SCALAPACK_LIBRARY_RECORDED="${LIB_DIR}/libscalapack"
    LAPACK_VERSION_RECORDED="$LAPACK_VERSION"
    BLAS_VERSION_RECORDED="$LAPACK_VERSION"
    LINK_LIBS="-L${LIB_DIR} -Wl,-rpath,${LIB_DIR} -lscalapack -llapack -lblas"
fi

echo "recorded solver: scalapack ${SCALAPACK_VERSION_RECORDED}"
echo "recorded lapack: ${LAPACK_VERSION_RECORDED}"
echo "recorded blas:   ${BLAS_VERSION_RECORDED}"
echo "link libs:       ${LINK_LIBS}"

run() {
    echo "+ $*"
    if [[ $DRY_RUN -eq 0 ]]; then
        "$@"
    fi
}

run_in_build() {
    echo "+ $*"
    if [[ $DRY_RUN -eq 0 ]]; then
        ( cd "$BUILD_DIR" && "$@" )
    fi
}

if [[ $USE_SYSTEM -eq 0 && $FORCE -eq 0 && -x "$DRIVER" && -f "$INFO_JSON" ]]; then
    echo "already built: $DRIVER (use --force to rebuild)"
    exit 0
fi

if [[ $USE_SYSTEM -eq 0 ]]; then
    echo "--- building pinned LAPACK ${LAPACK_VERSION} and ScaLAPACK ${SCALAPACK_VERSION} ---"
    run mkdir -p "$SRC_DIR" "$BUILD_DIR" "$PREFIX/downloads" "$LIB_DIR" "$BIN_DIR"
    if [[ $DRY_RUN -eq 1 ]]; then
        echo "+ curl -fSL ${LAPACK_URL} -o ${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz"
        echo "+ echo '${LAPACK_SHA256}  ${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz' | sha256sum -c -"
        echo "+ curl -fSL ${SCALAPACK_URL} -o ${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz"
        echo "+ echo '${SCALAPACK_SHA256}  ${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz' | sha256sum -c -"
        echo "+ tar -xzf ${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz -C ${SRC_DIR}"
        echo "+ tar -xzf ${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz -C ${SRC_DIR}"
        echo "+ cmake -S ${SRC_DIR}/lapack-${LAPACK_VERSION} -B ${BUILD_DIR}/lapack -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${PREFIX} -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_TESTING=OFF -DCBLAS=OFF -DLAPACKE=OFF -DCMAKE_Fortran_FLAGS=${FORTRAN_FLAGS}"
        echo "+ cmake --build ${BUILD_DIR}/lapack -j ${JOBS}"
        echo "+ cmake --install ${BUILD_DIR}/lapack"
        echo "+ cmake -S ${SRC_DIR}/scalapack-${SCALAPACK_VERSION} -B ${BUILD_DIR}/scalapack -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX=${PREFIX} -DCMAKE_INSTALL_LIBDIR=lib -DBUILD_TESTING=OFF -DSCALAPACK_BUILD_TESTS=OFF -DCMAKE_PREFIX_PATH=${PREFIX} -DCMAKE_C_COMPILER=${MPICC} -DCMAKE_Fortran_COMPILER=${MPIF90} -DMPI_C_COMPILER=${MPICC} -DMPI_Fortran_COMPILER=${MPIF90} -DBLAS_LIBRARIES=${LIB_DIR}/libblas.a -DLAPACK_LIBRARIES=${LIB_DIR}/liblapack.a -DCMAKE_Fortran_FLAGS=${FORTRAN_FLAGS}"
        echo "+ cmake --build ${BUILD_DIR}/scalapack -j ${JOBS}"
        echo "+ cmake --install ${BUILD_DIR}/scalapack"
    else
        mkdir -p "$SRC_DIR" "$BUILD_DIR" "$PREFIX/downloads" "$LIB_DIR" "$BIN_DIR"
        if [[ ! -f "${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz" ]]; then
            curl -fSL "${LAPACK_URL}" -o "${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz"
        fi
        echo "${LAPACK_SHA256}  ${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz" | sha256sum -c -
        if [[ ! -f "${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz" ]]; then
            curl -fSL "${SCALAPACK_URL}" -o "${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz"
        fi
        echo "${SCALAPACK_SHA256}  ${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz" | sha256sum -c -
        if [[ ! -d "${SRC_DIR}/lapack-${LAPACK_VERSION}" ]]; then
            tar -xzf "${PREFIX}/downloads/lapack-${LAPACK_VERSION}.tar.gz" -C "$SRC_DIR"
        fi
        if [[ ! -d "${SRC_DIR}/scalapack-${SCALAPACK_VERSION}" ]]; then
            tar -xzf "${PREFIX}/downloads/scalapack-${SCALAPACK_VERSION}.tar.gz" -C "$SRC_DIR"
        fi
        cmake -S "${SRC_DIR}/lapack-${LAPACK_VERSION}" -B "${BUILD_DIR}/lapack" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
            -DCMAKE_INSTALL_LIBDIR=lib \
            -DBUILD_TESTING=OFF -DCBLAS=OFF -DLAPACKE=OFF \
            -DCMAKE_Fortran_FLAGS="$FORTRAN_FLAGS"
        cmake --build "${BUILD_DIR}/lapack" -j "$JOBS"
        cmake --install "${BUILD_DIR}/lapack"
        cmake -S "${SRC_DIR}/scalapack-${SCALAPACK_VERSION}" -B "${BUILD_DIR}/scalapack" \
            -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$PREFIX" \
            -DCMAKE_INSTALL_LIBDIR=lib \
            -DBUILD_TESTING=OFF -DSCALAPACK_BUILD_TESTS=OFF \
            -DCMAKE_PREFIX_PATH="$PREFIX" \
            -DCMAKE_C_COMPILER="$MPICC" -DCMAKE_Fortran_COMPILER="$MPIF90" \
            -DMPI_C_COMPILER="$MPICC" -DMPI_Fortran_COMPILER="$MPIF90" \
            -DBLAS_LIBRARIES="${LIB_DIR}/libblas.a" \
            -DLAPACK_LIBRARIES="${LIB_DIR}/liblapack.a" \
            -DCMAKE_Fortran_FLAGS="$FORTRAN_FLAGS"
        cmake --build "${BUILD_DIR}/scalapack" -j "$JOBS"
        cmake --install "${BUILD_DIR}/scalapack"
    fi
fi

# --- build-info header and json ---------------------------------------------
CC_VERSION="$(compiler_version "$MPICC")"
FC_VERSION="$(compiler_version "$MPIF90")"
COMPILER_RECORDED="mpicc: ${CC_VERSION}; mpif90: ${FC_VERSION}"
GIT_COMMIT="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
if [[ -n "$(git -C "$REPO_ROOT" status --porcelain 2>/dev/null || true)" ]]; then
    GIT_DIRTY="true"
else
    GIT_DIRTY="false"
fi
PACKAGES_RECORDED="scalapack ${SCALAPACK_VERSION_RECORDED}; lapack ${LAPACK_VERSION_RECORDED}; blas ${BLAS_VERSION_RECORDED}"

c_escape() {
    printf '%s' "$1" | sed 's/\\/\\\\/g; s/"/\\"/g' | tr '\n' ' '
}

write_header() {
    cat > "$INFO_HEADER" <<EOF
#define EXTERNAL_SCALAPACK_VERSION "$(c_escape "$SCALAPACK_VERSION_RECORDED")"
#define EXTERNAL_SCALAPACK_LIBRARY "$(c_escape "$SCALAPACK_LIBRARY_RECORDED")"
#define EXTERNAL_LAPACK_VERSION "$(c_escape "$LAPACK_VERSION_RECORDED")"
#define EXTERNAL_BLAS_VERSION "$(c_escape "$BLAS_VERSION_RECORDED")"
#define EXTERNAL_COMPILER "$(c_escape "$COMPILER_RECORDED")"
#define EXTERNAL_PACKAGES "$(c_escape "$PACKAGES_RECORDED")"
#define EXTERNAL_GIT_COMMIT "$(c_escape "$GIT_COMMIT")"
#define EXTERNAL_GIT_DIRTY "$(c_escape "$GIT_DIRTY")"
EOF
}

if [[ $DRY_RUN -eq 1 ]]; then
    echo "+ write ${INFO_HEADER} (solver=${SCALAPACK_VERSION_RECORDED}, lapack=${LAPACK_VERSION_RECORDED}, blas=${BLAS_VERSION_RECORDED})"
else
    mkdir -p "$BUILD_DIR" "$BIN_DIR"
    write_header
    cat > "$INFO_JSON" <<EOF
{
  "backend": "scalapack",
  "solver_version": "$(c_escape "$SCALAPACK_VERSION_RECORDED")",
  "solver_library": "$(c_escape "$SCALAPACK_LIBRARY_RECORDED")",
  "lapack_version": "$(c_escape "$LAPACK_VERSION_RECORDED")",
  "blas_version": "$(c_escape "$BLAS_VERSION_RECORDED")",
  "compiler": "$(c_escape "$COMPILER_RECORDED")",
  "packages": "$(c_escape "$PACKAGES_RECORDED")",
  "git_commit": "$(c_escape "$GIT_COMMIT")",
  "git_dirty": ${GIT_DIRTY}
}
EOF
fi

run "$MPICC" -O2 -std=c11 -DNDEBUG -Wall -Wextra -include "$INFO_HEADER" \
    -I"$BUILD_DIR" -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/driver.c" -o "$BUILD_DIR/driver.o"
run "$MPICC" -O2 -std=c11 -DNDEBUG -Wall -Wextra -I"$SCRIPT_DIR" \
    -c "$SCRIPT_DIR/generator.c" -o "$BUILD_DIR/generator.o"
run_in_build "$MPIF90" -O2 -c "$SCRIPT_DIR/scalapack_wrapper.f90" \
    -o "$BUILD_DIR/scalapack_wrapper.o"
# shellcheck disable=SC2086
run "$MPIF90" -O2 "$BUILD_DIR/driver.o" "$BUILD_DIR/generator.o" \
    "$BUILD_DIR/scalapack_wrapper.o" -o "$DRIVER" $LINK_LIBS -lm

if [[ $DRY_RUN -eq 1 ]]; then
    echo "dry-run: no files were downloaded, built or modified"
else
    echo "built: $DRIVER"
    echo "build info: $INFO_JSON"
fi
