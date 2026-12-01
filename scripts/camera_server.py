#!/usr/bin/env python
"""
camera_server.py — RealSense (D435) の深度と左赤外線を、この Mac 内 (127.0.0.1) にだけ配信する。

    sudo "$(which python)" -I scripts/camera_server.py

macOS では RealSense に sudo が必要なので、root で動くのはこの小さなプロセスだけにする。
受け付ける要求は「最新フレームを返す」のみ。開始失敗やフレーム停止のときは自動で起動し直す。
カラー画像は macOS で不安定だったため使わない。
"""

import argparse
import json
import signal
import subprocess
import sys
import time

DEFAULT_ADDR = "tcp://127.0.0.1:5600"
WIDTH, HEIGHT, FPS = 640, 480, 15
STALL_S = 5.0  # この時間フレームが来なければ作り直す


def worker(addr: str) -> int:
    import numpy as np
    import pyrealsense2 as rs
    import zmq

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(addr)

    ctx = rs.context()
    cfg = rs.config()
    cfg.enable_stream(rs.stream.depth, WIDTH, HEIGHT, rs.format.z16, FPS)
    cfg.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
    pipe = rs.pipeline(ctx)
    profile = pipe.start(cfg)  # 失敗は例外 → プロセス終了 → 親が再起動
    device = profile.get_device()
    sensor = device.first_depth_sensor()
    if sensor.supports(rs.option.emitter_enabled):
        sensor.set_option(rs.option.emitter_enabled, 0.0)  # 投光なし (検出が良かった設定)
    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    header = {
        "ok": True, "width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
        "ppx": intr.ppx, "ppy": intr.ppy, "depth_scale": sensor.get_depth_scale(),
        "serial": device.get_info(rs.camera_info.serial_number),
    }
    print(f"配信開始: {addr}  serial={header['serial']}", flush=True)

    latest = None
    seq = 0
    last_frame = time.time()
    while True:
        ok, frames = pipe.try_wait_for_frames(200)
        if ok:
            d, ir = frames.get_depth_frame(), frames.get_infrared_frame(1)
            if d and ir:
                seq += 1
                last_frame = time.time()
                latest = (seq, last_frame, np.asanyarray(ir.get_data()).tobytes(), np.asanyarray(d.get_data()).tobytes())
        if time.time() - last_frame > STALL_S:
            print("フレームが停止しました。取得プロセスを作り直します", flush=True)
            return 3
        while sock.poll(0):
            sock.recv()  # 内容は見ない (要求 = 最新フレーム)
            if latest is None:
                sock.send_multipart([json.dumps({"ok": False, "error": "no frame yet"}).encode()])
            else:
                s, t, ir_b, d_b = latest
                sock.send_multipart([json.dumps(header | {"seq": s, "time": t}).encode(), ir_b, d_b])


def supervise(addr: str) -> None:
    child = None

    def stop(*_):
        if child is not None and child.poll() is None:
            child.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    failures = 0
    while True:
        started = time.time()
        child = subprocess.Popen([sys.executable, "-I", __file__, "--worker", "--addr", addr])
        code = child.wait()
        failures = failures + 1 if time.time() - started < 15 else 1
        delay = min(2 + failures, 10)
        print(f"取得プロセス終了 (code={code}, 連続 {failures} 回)。{delay} 秒後に再起動します", flush=True)
        if failures == 8:
            print("何度も失敗しています。カメラを抜き差しし、他にカメラを使うアプリが無いか確認してください", flush=True)
        time.sleep(delay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--addr", default=DEFAULT_ADDR)
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if not args.addr.startswith("tcp://127.0.0.1:"):
        raise SystemExit("安全のため 127.0.0.1 以外には配信しません")
    if args.worker:
        sys.exit(worker(args.addr))
    supervise(args.addr)


if __name__ == "__main__":
    main()
