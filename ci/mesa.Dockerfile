# The single container image (§4.3): golden-render CI job AND the devcontainer
# base, so dev and CI see the same rasteriser.
#
# Pinning model: the Ubuntu archive snapshot is the pin. Every apt package
# comes from snapshot.ubuntu.com as it stood at UBUNTU_SNAPSHOT, so a rebuild
# next year installs the same Mesa and VVL as one today, and the rasteriser
# the goldens were blessed on is reproducible without a pushed image. CI
# builds this file through the Actions cache (ci.yml). The resolved versions
# are recorded in /etc/ferridian-pins.txt. Bumping Mesa = move the snapshot +
# re-bless goldens in one deliberate PR (see goldens/README.md).
#
# The base image is pinned too, to the last one published before the snapshot:
# a newer base ships newer libc6/gcc-14-base than the snapshot has, and apt
# won't downgrade them. Move both together.

FROM ubuntu:noble-20261120.1@sha256:168a88cc61bdd95c8f871e3903d4e0a525e340c2b28a70dadd6d1503ecc7c391

ARG SLANG_VERSION=2026.13
# mesa-vulkan-drivers 25.2.8-0ubuntu0.24.04.5, VVL 1.3.275.0-1.
ARG UBUNTU_SNAPSHOT=20261207T000000Z
ARG DEBIAN_FRONTEND=noninteractive

# snapshot.ubuntu.com is HTTPS-only, so CA certificates come first, from the
# live archive (they don't touch rendering); everything else from the snapshot.
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates \
    && apt-get update --snapshot "${UBUNTU_SNAPSHOT}" \
    && apt-get install --snapshot "${UBUNTU_SNAPSHOT}" -y --no-install-recommends \
        curl git git-lfs xz-utils unzip zip \
        build-essential pkg-config cmake \
        libvulkan1 libvulkan-dev vulkan-tools vulkan-validationlayers \
        mesa-vulkan-drivers \
        openjdk-21-jdk-headless \
        # X11/EGL client libs so a windowed engine can run against the host
        # display (real-GPU path via /dev/dri); lavapipe needs none of this.
        libx11-6 libxrandr2 libxi6 libxcursor1 libxinerama1 libxext6 xauth \
        libegl1 libgl1 libxkbcommon0 \
        # Real-game harness (ci/run-live-client.sh, README "Real-game
        # harness recipe"): a virtual display to boot an actual Minecraft
        # client against, input synthesis to get through its menus, and a
        # screenshot path off that display. Plain apt packages here — we're
        # root in this image, with normal user namespaces, so none of the
        # `apt-get download` + `dpkg -x` + binary-patched-xkbcomp ceremony
        # the recipe originally needed under a rootless sandbox applies;
        # x11-xkb-utils/xkb-data just land at their normal Debian paths and
        # Xvfb finds them there. flite1-dev is here for its unversioned
        # /usr/lib/.../libflite.so symlink (libflite1 alone only ships the
        # versioned libflite.so.1, which JNA won't resolve): without it
        # Minecraft's narrator throws UnsatisfiedLinkError on boot and the
        # first-run accessibility screen renders "Narrator: Not Available",
        # an environment-dependent shape that a screen-scripted client
        # shouldn't have to account for.
        xvfb xdotool x11-apps x11-utils x11-xkb-utils xkb-data netpbm \
        flite1-dev \
    && rm -rf /var/lib/apt/lists/* \
    && dpkg-query -W mesa-vulkan-drivers vulkan-validationlayers libvulkan1 \
        > /etc/ferridian-pins.txt \
    && cat /etc/ferridian-pins.txt

# Slang (slangc) — the pack compiler toolchain. Version must match mise.toml.
RUN curl -fsSL -o /tmp/slang.tar.gz \
        "https://github.com/shader-slang/slang/releases/download/v${SLANG_VERSION}/slang-${SLANG_VERSION}-linux-x86_64.tar.gz" \
    && mkdir -p /opt/slang \
    && tar -xzf /tmp/slang.tar.gz -C /opt/slang \
    && rm /tmp/slang.tar.gz \
    && /opt/slang/bin/slangc -v

ENV PATH="/opt/slang/bin:${PATH}" \
    FERRIDIAN_SLANGC=/opt/slang/bin/slangc

# mise (task runner / tool pinning) system-wide.
RUN curl -fsSL https://mise.run | MISE_INSTALL_PATH=/usr/local/bin/mise sh

# rustup shared between root (CI) and the ubuntu user (devcontainer); the
# actual toolchain version comes from rust-toolchain.toml on first use.
ENV RUSTUP_HOME=/usr/local/rustup \
    CARGO_HOME=/usr/local/cargo \
    PATH="/usr/local/cargo/bin:${PATH}"
RUN curl --proto '=https' --tlsv1.2 -fsSL https://sh.rustup.rs \
        | sh -s -- -y --default-toolchain none --profile minimal --no-modify-path \
    # registry/ doesn't exist yet at this point; create it now so its
    # permissive mode is what gets copied into the named volume that mounts
    # over it later (an empty bind target created by Docker at run time would
    # otherwise land root-owned and unwritable by the ubuntu user).
    && mkdir -p "$CARGO_HOME/registry" \
    && chmod -R a+rwX "$RUSTUP_HOME" "$CARGO_HOME"

# Bake in the toolchain rust-toolchain.toml pins, so a run doesn't download
# it on first use (in CI, that was every run). Bumping the pin rebuilds from
# here down.
COPY rust-toolchain.toml /tmp/toolchain/rust-toolchain.toml
RUN cd /tmp/toolchain && rustup toolchain install \
    && chmod -R a+rwX "$RUSTUP_HOME" && rm -rf /tmp/toolchain

# Runtime dir some display plumbing expects when running windowed.
RUN mkdir -p /tmp/runtime-dir && chmod 1777 /tmp/runtime-dir
ENV XDG_RUNTIME_DIR=/tmp/runtime-dir

# ubuntu (uid 1000, present in this base image) owns its home dir's mise data
# subtree up front, mirroring the cargo/rustup trick above — otherwise the
# named volume the devcontainer mounts over it lands root-owned and the
# ubuntu user can't write to it without a one-off sudo chown.
RUN mkdir -p /home/ubuntu/.local/share/mise && chown -R ubuntu:ubuntu /home/ubuntu/.local
