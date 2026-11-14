#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "pydantic>=2,<3",
#     "pyzmq>=25,<28",
#     "typer>=0.12,<1",
#     "viser>=1,<2",
# ]
# ///

# ─── How to run ───
# 1. Install uv (if not installed):
#      curl -LsSf https://astral.sh/uv/install.sh | sh
# 2. Forward Quest ZMQ when using USB:
#      adb forward tcp:5557 tcp:5557
# 3. Run:
#      uv run view_zmq_poses.py
# 4. Open:
#      http://127.0.0.1:8080
# ─────────────────

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
import typer
import viser
import zmq


ZMQ_PORT: Final = 5557


class PoseValue(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)

    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]

    @property
    def position(self) -> tuple[float, float, float]:
        return self.pos

    @property
    def wxyz(self) -> tuple[float, float, float, float]:
        x, y, z, w = self.quat
        return w, x, y, z


class PosePacket(BaseModel):
    model_config = ConfigDict(frozen=True, extra="ignore", allow_inf_nan=False)

    message_schema: Literal["igris_ee_pose_v1"] = Field(alias="schema")
    seq: Annotated[int, Field(ge=1)]
    t_capture: float
    ee_frame: Literal["robot_base"]
    left: PoseValue
    right: PoseValue
    head: PoseValue | None = None


def main(
    host: Annotated[str, typer.Option(help="ZMQ publisher host")] = "127.0.0.1",
    web_port: Annotated[
        int,
        typer.Option(min=1, max=65535, help="Viser web port"),
    ] = 8080,
) -> None:
    endpoint = f"tcp://{host}:{ZMQ_PORT}"
    server = viser.ViserServer(host="127.0.0.1", port=web_port, verbose=False)
    server.scene.set_up_direction("+z")
    server.scene.add_grid(
        "/grid",
        width=2.0,
        height=2.0,
        cell_size=0.1,
        section_size=0.5,
        plane="xy",
    )
    server.scene.add_frame("/robot_base", axes_length=0.25, axes_radius=0.008)
    left = server.scene.add_frame(
        "/robot_base/left",
        axes_length=0.15,
        axes_radius=0.006,
        visible=False,
    )
    right = server.scene.add_frame(
        "/robot_base/right",
        axes_length=0.15,
        axes_radius=0.006,
        visible=False,
    )
    head = server.scene.add_frame(
        "/robot_base/head",
        axes_length=0.15,
        axes_radius=0.006,
        visible=False,
    )
    server.scene.add_label("/robot_base/left/label", "LEFT", position=(0.0, 0.0, 0.05))
    server.scene.add_label("/robot_base/right/label", "RIGHT", position=(0.0, 0.0, 0.05))
    server.scene.add_label("/robot_base/head/label", "HEAD", position=(0.0, 0.0, 0.05))

    typer.echo(f"Web: http://127.0.0.1:{web_port}")
    typer.echo(f"ZMQ: SUB {endpoint}")

    try:
        with zmq.Context() as context, context.socket(zmq.SUB) as subscriber:
            subscriber.setsockopt(zmq.LINGER, 0)
            subscriber.setsockopt(zmq.SUBSCRIBE, b"")
            subscriber.connect(endpoint)

            while True:
                payload = subscriber.recv()
                try:
                    packet = PosePacket.model_validate_json(payload)
                except ValidationError as error:
                    typer.echo(
                        f"Skipped invalid packet: {error.error_count()} field error(s).",
                        err=True,
                    )
                    continue

                left.position, left.wxyz, left.visible = packet.left.position, packet.left.wxyz, True
                right.position, right.wxyz, right.visible = packet.right.position, packet.right.wxyz, True
                if packet.head is not None:
                    head.position, head.wxyz, head.visible = packet.head.position, packet.head.wxyz, True
    except KeyboardInterrupt:
        typer.echo("Stopped.")
    finally:
        server.stop()


if __name__ == "__main__":
    typer.run(main)
