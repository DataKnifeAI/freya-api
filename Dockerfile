# freya-api Harbor image (library/freya-api).
# Build: docker build -t freya-api:local .
#
# debian slim (not distroless) so GIF modality can run ffmpeg.
# UID 65532 matches previous distroless nonroot and gallery PVC ownership.
#
# cargo-chef: cook deps when Cargo.lock unchanged; only recompile crate sources
# on typical main pushes. Stay on the rust:1.89 image toolchain — do not COPY
# rust-toolchain.toml (channel=stable + components) or rustup re-downloads on
# every planner rebuild. Do NOT add a `# syntax=docker/dockerfile:…` line
# (GitLab rootless buildkit — moby/buildkit#4073 / #4556).

FROM rust:1.89-bookworm AS chef
WORKDIR /src
RUN cargo install cargo-chef --locked --version 0.1.72

FROM chef AS planner
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo chef prepare --recipe-path recipe.json

FROM chef AS builder
COPY --from=planner /src/recipe.json recipe.json
RUN cargo chef cook --release --recipe-path recipe.json
COPY Cargo.toml Cargo.lock ./
COPY src ./src
RUN cargo build --release

FROM debian:bookworm-slim AS api
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 65532 nonroot \
    && useradd --uid 65532 --gid 65532 --no-create-home --shell /usr/sbin/nologin nonroot
COPY --from=builder /src/target/release/freya-api /usr/local/bin/freya-api
# packs are runtime-only (FREYA_PACKS_DIR); keep out of the builder so pack-only
# edits do not invalidate the cargo layer.
COPY packs /packs
USER 65532:65532
ENV FREYA_PACKS_DIR=/packs \
    FREYA_BIND=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/freya-api"]
