#!/usr/bin/env python
"""
sensor_server.py — Raspberry Pi で動かし、センサーの最新データを LAN 経由で Mac に配信する。

    python pi/sensor_server.py d435      # ロボット前面の RealSense D435 (深度 + 赤外線 + カラー)  既定ポート 5600
    python pi/sensor_server.py gemini    # アームの Orbbec Gemini 305 (カラー + 深度)              既定ポート 5601
    python pi/sensor_server.py lidar     # 上部の YDLIDAR T-mini Plus (1 回転ぶんの距離)           既定ポート 5602

通常は pi/run_sensors.sh が 3 つとも起動する。受け付ける要求は「最新データを返す」のみ (REQ/REP)。
取得に失敗したりデータが止まったりしたら、親プロセスが子プロセスを作り直す (Mac の camera_server.py と同じ作り)。

応答 (multipart): [JSON ヘッダ, 配列 1, 配列 2, ...]。ヘッダの "streams" が各配列の名前・型・形を示す。
LiDAR の角度は 度、0 = LiDAR の正面、反時計回りが正。距離は m。
"""

import argparse
import json
import signal
import subprocess
import sys
import time

import os

FPS = int(os.environ.get("SENSOR_FPS", "15"))              # カメラの fps (30 は USB 電流・CPU に注意。tmp の検証で確認)
GEMINI_DEPTH = os.environ.get("GEMINI_DEPTH", "1") == "1"   # 0: Gemini は深度を取らない (カラーだけ。掴みは深度を使わない)
D435_DEPTH = os.environ.get("D435_DEPTH", "1") == "1"
PORTS = {"d435": 5600, "gemini": 5601, "lidar": 5602}
STALL_S = 5.0  # この時間データが来なければ作り直す


def pack(header: dict, arrays: dict) -> list[bytes]:
    streams = [{"name": k, "dtype": str(v.dtype), "shape": list(v.shape)} for k, v in arrays.items()]
    return [json.dumps({**header, "streams": streams}).encode(), *[v.tobytes() for v in arrays.values()]]


# ---------------------------------------------------------------- D435
def open_d435(width=640, height=480, fps=None):
    import pyrealsense2 as rs

    fps = fps or FPS
    cfg = rs.config()
    if D435_DEPTH:
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        cfg.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, fps)
    cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, fps)
    pipe = rs.pipeline()
    profile = pipe.start(cfg)  # 失敗は例外 → プロセス終了 → 親が再起動
    device = profile.get_device()
    depth_scale = None
    if D435_DEPTH:
        # 深度を使うときだけ、深度センサーへ制御コマンドを送る。カラーだけのときは、送らない
        # (2026-12-29: USB コントローラーが落ちる前に、この種の制御コマンド (UVC unit 3) が、応答しなくなった。コマンドを減らして、様子を見る)
        sensor = device.first_depth_sensor()
        if sensor.supports(rs.option.emitter_enabled):
            sensor.set_option(rs.option.emitter_enabled, 0.0)  # 投光なし (赤外線画像に点模様が出ない)
        depth_scale = sensor.get_depth_scale()
    # 深度をカラー画像の座標に合わせる。逆 (カラーを深度に合わせる) だと、深度が取れない画素 (床の近距離など) が
    # 黒くなり、大豆が写らない。カラーはそのまま残し、深度の欠けは欠けとして扱う。座標系と内部パラメータはカラーのもの。
    align = rs.align(rs.stream.color)
    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    header = {"ok": True, "width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
              "ppx": intr.ppx, "ppy": intr.ppy, "depth_scale": depth_scale,
              "serial": device.get_info(rs.camera_info.serial_number)}

    def grab():
        ok, frames = pipe.try_wait_for_frames(200)
        if not ok:
            return None
        import numpy as np

        if not D435_DEPTH:
            c = frames.get_color_frame()
            return {"color": np.asanyarray(c.get_data()).copy()} if c else None
        frames = align.process(frames)
        d, ir, c = frames.get_depth_frame(), frames.get_infrared_frame(1), frames.get_color_frame()
        if not (d and ir and c):
            return None

        return {"ir": np.asanyarray(ir.get_data()).copy(), "depth": np.asanyarray(d.get_data()).copy(),
                "color": np.asanyarray(c.get_data()).copy()}

    return header, grab, pipe.stop


# ---------------------------------------------------------------- Gemini 305
def lock_gemini_exposure(pipe, warm_frames: int = 45) -> None:
    """自動露出と自動ホワイトバランスを、起動直後の値で固定する。自動のままだと、腕が動くたびに明るさと色が揺れ、
    豆の色 (色相・彩度) で探す処理が、豆を見失う (記録した画像で確認)。照明が変わったら、センサー配信を起動し直す。"""
    from pyorbbecsdk import OBPropertyID as P

    dev = pipe.get_device()
    for _ in range(warm_frames):       # 自動調整が落ち着くまで、フレームを流す
        pipe.wait_for_frames(200)
    try:
        vals = {n: dev.get_int_property(getattr(P, n)) for n in ("OB_PROP_COLOR_EXPOSURE_INT", "OB_PROP_COLOR_GAIN_INT", "OB_PROP_COLOR_WHITE_BALANCE_INT")}
        dev.set_bool_property(P.OB_PROP_COLOR_AUTO_EXPOSURE_BOOL, False)
        dev.set_bool_property(P.OB_PROP_COLOR_AUTO_WHITE_BALANCE_BOOL, False)
        for n, v in vals.items():
            dev.set_int_property(getattr(P, n), v)
        for env, name in (("GEMINI_EXPOSURE", "OB_PROP_COLOR_EXPOSURE_INT"), ("GEMINI_GAIN", "OB_PROP_COLOR_GAIN_INT")):      # 手動で上書き (昼の明るい部屋で、学習データの明るさ (平均 約 100) に合わせる)
            if os.environ.get(env):
                vals[name] = int(os.environ[env])
                dev.set_int_property(getattr(P, name), vals[name])
        print(f"Gemini: 露出とホワイトバランスを固定しました {vals}", flush=True)
    except Exception as e:  # noqa: BLE001 — 固定できなくても配信は続ける
        print(f"Gemini: 露出の固定に失敗しました ({e})。自動のままです", flush=True)


def open_gemini(width=640, height=480, fps=None):
    """Orbbec SDK (pyorbbecsdk v2) でカラーと深度を取る。Gemini 305 は Orbbec SDK v2 系 (pyorbbecsdk2) を使う。"""
    import cv2
    import numpy as np
    from pyorbbecsdk import AlignFilter, Config, OBFormat, OBSensorType, OBStreamType, Pipeline

    fps = fps or FPS
    pipe = Pipeline()
    cfg = Config()
    def pick(sensor, fmt):
        """解像度と fps を下げて USB の電流を抑える。Pi 5 は PD 電源でないと USB 全体が 600mA に制限され、
        既定の 848x530/30fps だと D435 と同時に動かしたとき過電流で全ての USB が切れる。"""
        profiles = pipe.get_stream_profile_list(sensor)
        try:
            return profiles.get_video_stream_profile(width, height, fmt, fps)
        except Exception:
            return profiles.get_default_video_stream_profile()

    color_profile = pick(OBSensorType.COLOR_SENSOR, OBFormat.MJPG)
    cfg.enable_stream(color_profile)
    try:
        if not GEMINI_DEPTH:
            raise RuntimeError("GEMINI_DEPTH=0")
        depth_profile = pick(OBSensorType.DEPTH_SENSOR, OBFormat.Y16)
        cfg.enable_stream(depth_profile)
    except Exception as e:  # 深度なしでもカラーは配信する
        print(f"Gemini: 深度を有効にできません ({e})。カラーのみ配信します", flush=True)
        depth_profile = None
    pipe.start(cfg)
    if os.environ.get("GEMINI_LOCK", "1") == "1":
        lock_gemini_exposure(pipe)
    # Gemini はカラーと深度が別のカメラで、画素の位置が合わない。深度をカラー画像の座標に合わせる (ソフトウェア)
    align = AlignFilter(align_to_stream=OBStreamType.COLOR_STREAM)
    header = {"ok": True, "serial": "gemini305", "has_depth": depth_profile is not None}
    if depth_profile is not None:
        try:
            intr = depth_profile.get_intrinsic()
            header |= {"width": intr.width, "height": intr.height, "fx": intr.fx, "fy": intr.fy,
                       "ppx": intr.cx, "ppy": intr.cy}
        except Exception:
            pass

    def to_bgr(frame):
        data = np.asanyarray(frame.get_data())
        w, h, fmt = frame.get_width(), frame.get_height(), frame.get_format()
        if fmt == OBFormat.MJPG:
            return cv2.imdecode(data, cv2.IMREAD_COLOR)
        if fmt == OBFormat.RGB:
            return cv2.cvtColor(data.reshape(h, w, 3), cv2.COLOR_RGB2BGR)
        if fmt == OBFormat.BGR:
            return data.reshape(h, w, 3).copy()
        if fmt == OBFormat.YUYV:
            return cv2.cvtColor(data.reshape(h, w, 2), cv2.COLOR_YUV2BGR_YUY2)
        raise RuntimeError(f"未対応のカラー形式です: {fmt}")

    def grab():
        frames = pipe.wait_for_frames(200)
        if frames is None:
            return None
        if depth_profile is not None:
            aligned = align.process(frames)
            if aligned is not None:
                frames = aligned.as_frame_set()
        c = frames.get_color_frame()
        if c is None:
            return None
        out = {"color": to_bgr(c)}
        d = frames.get_depth_frame() if depth_profile is not None else None
        if d is not None:
            arr = np.frombuffer(d.get_data(), np.uint16).reshape(d.get_height(), d.get_width())
            out["depth"] = arr.copy()
            header["depth_scale"] = float(d.get_depth_scale()) / 1000.0  # Orbbec の係数は mm 単位。画素の値 × これ = m
        return out

    return header, grab, pipe.stop


# ---------------------------------------------------------------- LiDAR
def open_lidar(port="/dev/ttyUSB0", baud=230400, lidar_type="triangle", freq=10.0, sample_rate=4):
    """YDLIDAR T-mini Plus。公式の ydlidar Python SDK (YDLidar-SDK) が必要。"""
    import numpy as np
    import ydlidar

    ydlidar.os_init()
    laser = ydlidar.CYdLidar()
    laser.setlidaropt(ydlidar.LidarPropSerialPort, port)
    laser.setlidaropt(ydlidar.LidarPropSerialBaudrate, baud)
    laser.setlidaropt(ydlidar.LidarPropLidarType, ydlidar.TYPE_TOF if lidar_type == "tof" else ydlidar.TYPE_TRIANGLE)
    laser.setlidaropt(ydlidar.LidarPropDeviceType, ydlidar.YDLIDAR_TYPE_SERIAL)
    laser.setlidaropt(ydlidar.LidarPropScanFrequency, float(freq))
    laser.setlidaropt(ydlidar.LidarPropSampleRate, int(sample_rate))
    laser.setlidaropt(ydlidar.LidarPropSingleChannel, False)
    laser.setlidaropt(ydlidar.LidarPropIntenstiy, False)
    laser.setlidaropt(ydlidar.LidarPropMaxAngle, 180.0)
    laser.setlidaropt(ydlidar.LidarPropMinAngle, -180.0)
    laser.setlidaropt(ydlidar.LidarPropMaxRange, 12.0)
    laser.setlidaropt(ydlidar.LidarPropMinRange, 0.05)
    if not (laser.initialize() and laser.turnOn()):
        raise RuntimeError(f"LiDAR を開始できません: {laser.DescribeError()}")
    scan = ydlidar.LaserScan()

    def grab():
        if not laser.doProcessSimple(scan) or len(scan.points) == 0:
            return None
        pts = np.array([(np.degrees(p.angle), p.range) for p in scan.points if p.range > 0], np.float32)
        if len(pts) == 0:
            return None
        return {"angle_deg": pts[:, 0].copy(), "range_m": pts[:, 1].copy()}

    return {"ok": True, "serial": "lidar"}, grab, laser.turnOff


# ---------------------------------------------------------------- サーバー
def worker(args) -> int:
    import zmq

    sock = zmq.Context.instance().socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(f"tcp://{args.bind}:{args.port}")
    if args.sensor == "d435":
        header, grab, close = open_d435()
    elif args.sensor == "gemini":
        header, grab, close = open_gemini()
    else:
        header, grab, close = open_lidar(args.lidar_port, args.lidar_baud, args.lidar_type)
    print(f"配信開始: {args.sensor} tcp://{args.bind}:{args.port}", flush=True)

    # 止められたとき (SIGTERM) は、カメラを正しく止める。強制終了すると D435 が異常な状態 (Invalid SKU) になることがある
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        return serve(sock, header, grab, args.sensor)
    finally:
        try:
            close()
        except Exception:
            pass


RECORD_ROOT = os.path.expanduser("~/recordings")


class FrameRecorder:
    """受け取った全フレーム (カラー) を、JPEG で ~/recordings/<名前>/ に保存する。index.csv に (連番, 撮影時刻) を残す。"""

    def __init__(self, name: str, sensor: str):
        import re

        if not re.fullmatch(r"[A-Za-z0-9_\-]+", name):
            raise ValueError("名前は英数字と _ - だけ")
        self.dir = os.path.join(RECORD_ROOT, name, sensor)
        os.makedirs(self.dir, exist_ok=True)
        self.index = open(os.path.join(self.dir, "index.csv"), "w")
        self.index.write("seq,time\n")
        self.n = 0

    def add(self, seq: int, t: float, color) -> None:
        import cv2

        cv2.imwrite(os.path.join(self.dir, f"{seq:07d}.jpg"), color, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.index.write(f"{seq},{t:.4f}\n")
        self.n += 1

    def close(self) -> int:
        self.index.close()
        return self.n


def serve(sock, header, grab, sensor: str = "sensor") -> int:
    latest, seq, last_frame = None, 0, time.time()
    rec: FrameRecorder | None = None
    while True:
        data = grab()
        if data is not None:
            seq += 1
            last_frame = time.time()
            latest = (seq, last_frame, data)
            if rec is not None and "color" in data:
                rec.add(seq, last_frame, data["color"])
        if time.time() - last_frame > STALL_S:
            print("データが停止しました。取得プロセスを作り直します", flush=True)
            return 3
        while sock.poll(0 if data is not None else 20):
            req = sock.recv()  # b"get" = 全部 / b"jpeg" = カラーだけを JPEG で (約 1/30 の大きさ。Wi-Fi で速い) / rec_start:名前 / rec_stop
            if req.startswith(b"rec_start:"):
                try:
                    if rec is not None:
                        rec.close()
                    rec = FrameRecorder(req.split(b":", 1)[1].decode(), sensor)
                    sock.send(json.dumps({"ok": True, "dir": rec.dir, "time": time.time()}).encode())
                except Exception as e:  # noqa: BLE001
                    rec = None
                    sock.send(json.dumps({"ok": False, "error": str(e)}).encode())
                continue
            if req == b"rec_stop":
                n = rec.close() if rec is not None else 0
                rec = None
                sock.send(json.dumps({"ok": True, "frames": n, "time": time.time()}).encode())
                continue
            if latest is None:
                sock.send_multipart([json.dumps({"ok": False, "error": "no data yet"}).encode()])
            else:
                s, t, arrays = latest
                if req == b"jpeg" and "color" in arrays:
                    import cv2

                    ok, buf = cv2.imencode(".jpg", arrays["color"], [cv2.IMWRITE_JPEG_QUALITY, 92])
                    head = header | {"seq": s, "time": t, "streams": [{"name": "color", "encoding": "jpeg"}]}
                    sock.send_multipart([json.dumps(head).encode(), buf.tobytes()])
                else:
                    sock.send_multipart(pack(header | {"seq": s, "time": t}, arrays))


def supervise(argv: list[str]) -> None:
    child = None

    def stop(*_):
        if child is not None and child.poll() is None:
            child.terminate()   # 子がカメラを止めるのを待つ。止まらなければ強制終了
            try:
                child.wait(5)
            except subprocess.TimeoutExpired:
                child.kill()
        sys.exit(0)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    failures = 0
    while True:
        started = time.time()
        child = subprocess.Popen([sys.executable, __file__, "--worker", *argv])
        code = child.wait()
        failures = failures + 1 if time.time() - started < 15 else 1
        delay = min(2 + failures, 10)
        print(f"取得プロセス終了 (code={code}, 連続 {failures} 回)。{delay} 秒後に再起動します", flush=True)
        if failures == 8:
            print("何度も失敗しています。センサーの接続 (USB) と他のプロセスを確認してください", flush=True)
        time.sleep(delay)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("sensor", choices=sorted(PORTS))
    ap.add_argument("--bind", default="0.0.0.0", help="待ち受けるアドレス (LAN の IP に絞ると安全)")
    ap.add_argument("--port", type=int)
    ap.add_argument("--lidar-port", default="/dev/ttyUSB0")
    ap.add_argument("--lidar-baud", type=int, default=230400)
    ap.add_argument("--lidar-type", choices=["triangle", "tof"], default="triangle")
    ap.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    args.port = args.port or PORTS[args.sensor]
    if args.worker:
        sys.exit(worker(args))
    argv = [args.sensor, "--bind", args.bind, "--port", str(args.port), "--lidar-port", args.lidar_port,
            "--lidar-baud", str(args.lidar_baud), "--lidar-type", args.lidar_type]
    supervise(argv)


if __name__ == "__main__":
    main()
