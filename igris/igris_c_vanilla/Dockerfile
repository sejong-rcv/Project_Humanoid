# IGRIS-C vanilla: vendor SDK (igris_c_sdk_public) + vendor MuJoCo sim stack (onboard ws 2.1.0post1), unmodified.
# Why a container: the vendor binaries need glibc 2.38 / ROS 2 Jazzy, i.e. Ubuntu 24.04.
FROM ros:jazzy-ros-base

ARG ONNXRUNTIME_VERSION=1.20.1
ENV DEBIAN_FRONTEND=noninteractive

# Runtime libs the vendor binaries link against (see README "의존성") + toolchain for RBDL/SDK examples.
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake git wget unzip ca-certificates \
      libeigen3-dev libboost-dev \
      libfmt9 libyaml-cpp0.8 libspdlog1.12 libncurses6 \
      libglfw3 libglfw3-dev libgl1-mesa-dev libgl1-mesa-dri libglx-mesa0 libegl1 libopengl0 \
      libxrandr2 libxinerama1 libxcursor1 libxi6 xvfb \
      libssl-dev python3-pip python3-yaml \
      ros-jazzy-xacro ros-jazzy-urdfdom ros-jazzy-sensor-msgs ros-jazzy-nav-msgs \
      ros-jazzy-statistics-msgs ros-jazzy-rosgraph-msgs ros-jazzy-ament-index-cpp \
 && rm -rf /var/lib/apt/lists/*

# ---- RBDL 3.3.1 (+urdfreader): binaries need librbdl.so.3.3.1, not in apt -> source build ----
RUN git clone --depth 1 --branch v3.3.1 --recursive https://github.com/rbdl/rbdl.git /tmp/rbdl \
 && cmake -S /tmp/rbdl -B /tmp/rbdl/build -DCMAKE_BUILD_TYPE=Release \
      -DCMAKE_INSTALL_PREFIX=/usr/local -DRBDL_BUILD_ADDON_URDFREADER=ON \
 && cmake --build /tmp/rbdl/build -j"$(nproc)" && cmake --install /tmp/rbdl/build \
 && rm -rf /tmp/rbdl && ldconfig

# ---- ONNX Runtime: controller `sim` needs libonnxruntime.so.1 with VERS_1.20.1 symbols ----
# The tarball's SONAME is libonnxruntime.so.1.20.1, so ldconfig never registers ".so.1";
# put a link under that exact name on the default loader path.
RUN wget -q "https://github.com/microsoft/onnxruntime/releases/download/v${ONNXRUNTIME_VERSION}/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}.tgz" -O /tmp/ort.tgz \
 && tar xzf /tmp/ort.tgz -C /tmp \
 && cp -a /tmp/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION}/lib/. /usr/local/lib/ \
 && rm -rf /tmp/ort.tgz /tmp/onnxruntime-linux-x64-${ONNXRUNTIME_VERSION} \
 && ln -sf "/usr/local/lib/$(cd /usr/local/lib && ls libonnxruntime.so.1.* | head -1)" /usr/lib/x86_64-linux-gnu/libonnxruntime.so.1 \
 && ldconfig
ENV LD_LIBRARY_PATH=/usr/local/lib

# ---- vendor onboard tree, as received (ws.zip) -> /robros/ws, the path it was built for ----
# Dropped: colcon build/ + log/ + launch_params_* temp files + macOS zip residue. Not used at runtime.
COPY vendor/ws.zip /tmp/ws.zip
RUN mkdir -p /robros && cd /robros \
 && unzip -q /tmp/ws.zip -x '__MACOSX/*' 'ws/build/*' 'ws/log/*' 'ws/launch_params_*' '*/.DS_Store' \
 && rm /tmp/ws.zip \
 && find /robros/ws -type f \( -path '*/lib/*' -o -name manager -o -name '*.sh' -o -name '*.py' \) -exec chmod +x {} +
# The zip was made on macOS and stores every file as -rw-r--r-- (execute bits lost), so
# `ros2 launch` reports "executable 'shm_zero_node' not found". The chmod above restores them.

# ---- vendor robot configs, as received from the NUC (/robros/configs) ----
COPY vendor/configs /robros/configs

# ---- the ONE runtime delta (vendor files above stay byte-identical) ----
# configs/cyclonedds/cyclonedds.xml pins the NUC NIC "eno1"; a container has no eno1, so DDS
# would never come up. The sim launches with a derived robot.yaml whose only change is the
# CycloneDDS URI (asserted below: exactly one line differs).
RUN printf '%s\n' '<CycloneDDS><Domain id="any"><General><Interfaces>' \
      '  <NetworkInterface autodetermine="true"/>' \
      '</Interfaces></General></Domain></CycloneDDS>' > /robros/cyclonedds_docker.xml \
 && sed 's#file:///robros/configs/cyclonedds/cyclonedds.xml#file:///robros/cyclonedds_docker.xml#' \
      /robros/configs/robot.yaml > /robros/robot_docker.yaml \
 && [ "$(diff /robros/configs/robot.yaml /robros/robot_docker.yaml | grep -c '^[<>]')" = 2 ]
ENV CYCLONEDDS_URI=file:///robros/cyclonedds_docker.xml
ENV ROS_DOMAIN_ID=0

# ---- vendor SDK (git archive of the release tag) -> /opt/igris_c_sdk_public ----
# C++ examples prebuilt (imgui is fetched by the vendor CMake on configure); Python wheel installed.
COPY vendor/igris_c_sdk_public.tar /tmp/sdk.tar
RUN tar xf /tmp/sdk.tar -C /opt && rm /tmp/sdk.tar \
 && cmake -S /opt/igris_c_sdk_public/cyclonedds -B /opt/igris_c_sdk_public/cyclonedds/build -DCMAKE_BUILD_TYPE=Release \
 && cmake --build /opt/igris_c_sdk_public/cyclonedds/build -j"$(nproc)" \
 && pip3 install --no-cache-dir --break-system-packages /opt/igris_c_sdk_public/dist/igris_c_sdk-*.whl numpy

# ---- shell env + entrypoint ----
COPY entrypoint.sh /usr/local/bin/igris-entrypoint
COPY bringup.py    /usr/local/bin/igris-bringup
RUN chmod +x /usr/local/bin/igris-entrypoint /usr/local/bin/igris-bringup \
 && printf '%s\n' '. /opt/ros/jazzy/setup.bash' '. /robros/ws/install/setup.bash' > /etc/profile.d/igris_c.sh \
 && echo '. /etc/profile.d/igris_c.sh' >> /etc/bash.bashrc

WORKDIR /robros
ENTRYPOINT ["/usr/local/bin/igris-entrypoint"]
CMD []
