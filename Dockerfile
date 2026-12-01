# freya-api Harbor image (library/freya-api).
# Build: docker build -t freya-api:local .
#
# debian slim (not distroless) so GIF modality can run ffmpeg.
# UID 65532 matches previous distroless nonroot and gallery PVC ownership.

FROM rust:1.88-bookworm AS builder
WORKDIR /src
COPY Cargo.toml Cargo.lock rust-toolchain.toml ./
COPY src ./src
COPY packs ./packs
RUN cargo build --release

FROM debian:bookworm-slim AS api
RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 65532 nonroot \
    && useradd --uid 65532 --gid 65532 --no-create-home --shell /usr/sbin/nologin nonroot
COPY --from=builder /src/target/release/freya-api /usr/local/bin/freya-api
COPY packs /packs
USER 65532:65532
ENV FREYA_PACKS_DIR=/packs \
    FREYA_BIND=0.0.0.0:8080
EXPOSE 8080
ENTRYPOINT ["/usr/local/bin/freya-api"]
