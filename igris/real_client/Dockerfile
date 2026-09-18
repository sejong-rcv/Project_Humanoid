FROM igris-c-vanilla:2.1.0post1
# Reuse the verified Ubuntu 24.04 / Python 3.12 vendor SDK, without its sim entrypoint.
# Leave the distro-managed NumPy in place; install core's NumPy in /usr/local.
RUN python3 -m pip install --no-cache-dir --break-system-packages --ignore-installed \
    pyzmq==27.1.0 numpy==2.4.4 websockets==16.0
ENV PYTHONPATH=""
WORKDIR /client
ENTRYPOINT ["python3"]
CMD ["--version"]
