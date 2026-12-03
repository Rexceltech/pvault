# syntax=docker/dockerfile:1
ARG BUILDER_IMAGE=docker.io/library/rust:1-trixie
FROM ${BUILDER_IMAGE} AS builder

ARG TARGETARCH
ARG PVAULT_BUILD_SHA=unknown
ARG PVAULT_BUILD_BRANCH=unknown
ARG CARGO_HOME=/cargo-cache
ARG SCCACHE_DIR=/sccache

ENV PVAULT_BUILD_SHA=${PVAULT_BUILD_SHA} \
    PVAULT_BUILD_BRANCH=${PVAULT_BUILD_BRANCH} \
    CARGO_HOME=${CARGO_HOME} \
    SCCACHE_DIR=${SCCACHE_DIR}

WORKDIR /build

COPY Cargo.toml Cargo.lock ./
COPY .cargo ./.cargo
COPY crates ./crates
COPY docs ./docs

RUN --mount=type=cache,target=/cargo-cache/registry,sharing=locked \
    --mount=type=cache,target=/cargo-cache/git,sharing=locked \
    --mount=type=cache,target=/sccache,sharing=shared \
    mkdir -p "${CARGO_HOME}" "${SCCACHE_DIR}" && \
    if [ "${TARGETARCH:-}" = "arm64" ] || [ "$(uname -m)" = "aarch64" ]; then export JEMALLOC_SYS_WITH_LG_PAGE=16; fi && \
    if command -v sccache >/dev/null 2>&1; then export RUSTC_WRAPPER=sccache; fi && \
    cargo build --locked --release -p pvault-cli --bin pvault && \
    strip /build/target/release/pvault && \
    /build/target/release/pvault --help >/dev/null

FROM gcr.io/distroless/cc-debian13:nonroot AS oss

ARG PVAULT_BUILD_SHA=unknown
ARG PVAULT_BUILD_BRANCH=unknown
LABEL org.opencontainers.image.title="pvault" \
      org.opencontainers.image.description="Zero-copy referential compression, indexing, and 3D structural homology engine for protein sequence clusters (.pvault) and conformational ensembles (.p3d)." \
      org.opencontainers.image.source="https://github.com/Rexceltech/pvault" \
      org.opencontainers.image.licenses="AGPL-3.0-or-later" \
      org.opencontainers.image.revision="${PVAULT_BUILD_SHA}" \
      io.rexceltech.pvault.branch="${PVAULT_BUILD_BRANCH}" \
      io.rexceltech.pvault.runtime="distroless-oss-cli"

COPY --from=builder /build/target/release/pvault /usr/local/bin/pvault

ENV PVAULT_DATA_DIR=/data \
    PVAULT_BUILD_SHA=${PVAULT_BUILD_SHA} \
    PVAULT_BUILD_BRANCH=${PVAULT_BUILD_BRANCH} \
    MALLOC_CONF="percpu_arena:percpu,background_thread:true" \
    _RJEM_MALLOC_CONF="percpu_arena:percpu,background_thread:true"

USER nonroot:nonroot
ENTRYPOINT ["/usr/local/bin/pvault"]
CMD ["--help"]
