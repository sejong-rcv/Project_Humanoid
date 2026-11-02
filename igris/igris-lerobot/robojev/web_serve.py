"""Serve one RoboJev application on loopback and the existing Tailscale interface."""

import argparse
import ipaddress
import os
import socket
import subprocess

import uvicorn


def listen_addresses(local_only=False):
    addresses = ["127.0.0.1"]
    if not local_only:
        result = subprocess.run(
            ["tailscale", "ip", "-4"], check=True, capture_output=True, text=True, timeout=10
        )
        address = ipaddress.ip_address(result.stdout.strip())
        if address not in ipaddress.ip_network("100.64.0.0/10"):
            raise ValueError("Expected an IPv4 address on the Tailscale interface")
        addresses.append(str(address))
    return addresses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument(
        "--local-only", action="store_true",
        default=os.environ.get("ROBOJEV_WEB_TAILSCALE", "1") == "0",
    )
    args = parser.parse_args()
    sockets = []
    try:
        for address in listen_addresses(args.local_only):
            listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sockets.append(listener)
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind((address, args.port))
            listener.listen(socket.SOMAXCONN)
            print(f"RoboJev web: http://{address}:{args.port}", flush=True)
        uvicorn.Server(uvicorn.Config("web_app:app", port=args.port, log_level="info")).run(sockets=sockets)
    finally:
        for listener in sockets:
            listener.close()


if __name__ == "__main__":
    main()
