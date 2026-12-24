"""
pointing.py — Claude に大豆上の 1 点を答えさせ、深度から 3D 位置を求める (SAM3.1 の補助)。

    1. 固定カメラ (D435) の赤外線画像を Claude に見せ、大豆上の点 (画素) を受け取る
    2. その点を含む「周りの床より高い画素のまとまり」をコードが取り出す
    3. まとまりの中心を 3D 座標にする。大きさが大豆の範囲外なら採用しない
"""

from __future__ import annotations

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.llm import client as llm_client
from tissue_pickup.vision import camera
from tissue_pickup.vision import handeye

MIN_HEIGHT_M = 0.004     # 周りの床よりこれ以上高い画素を「物」とする (深度の揺れより大きく)
MAX_HEIGHT_M = 0.12
FLOOR_WINDOW_PX = 60     # 床の高さを調べる範囲 (点の周り ± この画素)
SNAP_PX = 4              # 点が物から外れていても、この距離以内の物は拾う
UPSCALE = 2              # LLM には切り出しを拡大して見せる

SYSTEM = """You look at one enlarged colour image from a camera on the front of a small robot that sees the floor in front of it.
Find ONE soybean (a small pale-yellow bean, about 8 mm) lying on the floor and give ONE pixel on it, near its middle. Ignore the
robot, tweezers, cables, furniture, floor patterns and specks. If you cannot see a soybean or are not sure, say so; never guess.
Reply with ONLY the JSON object requested, "reason" in short Japanese."""


class NotVisible(camera.LocalizeError):
    """Claude が「爪に挟んだ大豆が見えない」と答えた。"""


def ask_point(ir: np.ndarray, instruction: str = "", model: str = "", roi: tuple = camera.ROI) -> tuple[int, int] | None:
    """Claude に大豆上の点を聞く。戻り値は元画像の画素 (u, v)。無ければ None。"""
    x1, y1, x2, y2 = roi
    crop = cv2.resize(ir[y1:y2, x1:x2], None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
    h, w = crop.shape[:2]
    text = (f"Operator instruction: {instruction or '(none)'}\n"
            f"The image is {w}x{h} pixels; u is from the left edge, v from the top edge. "
            'JSON: {"found": bool, "u": integer, "v": integer, "reason": str}')
    answer = llm_client.ask_json(SYSTEM, text, [("FLOOR", crop if crop.ndim == 3 else cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))], model)
    print(f"  LLM: {answer}")
    if answer.get("found") is not True:
        return None
    try:
        u, v = float(answer["u"]), float(answer["v"])
    except (KeyError, TypeError, ValueError):
        raise camera.LocalizeError(f"LLM の点を読めません: {answer}") from None
    if not (0 <= u < w and 0 <= v < h):
        raise camera.LocalizeError(f"LLM の点 ({u:.0f}, {v:.0f}) が画像の外です")
    return int(u / UPSCALE) + x1, int(v / UPSCALE) + y1


HELD_SYSTEM = """You look at one enlarged grayscale infrared crop from a fixed camera. A robot arm holds a small crumpled white
tissue between its two gripper jaws. The jaws are also white plastic: they are NOT the tissue. Give a tight bounding box
around the visible tissue only. If you cannot see the tissue or cannot tell it apart from the jaws, say so; never guess.
Reply with ONLY the JSON object requested, "reason" in short Japanese."""
HELD_DEPTH_BAND_M = 0.04   # 枠の中で、奥行きの中央値からこれ以上離れた画素 (腕の別の部分など) は除く


def ask_held_box(ir: np.ndarray, crop_box: tuple, model: str = "") -> tuple[int, int, int, int] | None:
    """爪に挟んだ大豆を囲む枠を Claude に聞く。戻り値は元画像の画素 (x1, y1, x2, y2)。無ければ None。"""
    cx1, cy1, cx2, cy2 = crop_box
    scale = handeye.HELD_UPSCALE
    crop = cv2.resize(ir[cy1:cy2, cx1:cx2], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    h, w = crop.shape[:2]
    text = (f"The image is {w}x{h} pixels; x is from the left edge, y from the top edge. "
            'JSON: {"found": bool, "x1": integer, "y1": integer, "x2": integer, "y2": integer, "reason": str}')
    answer = llm_client.ask_json(HELD_SYSTEM, text, [("ARM", cv2.cvtColor(crop, cv2.COLOR_GRAY2BGR))], model)
    print(f"  LLM: {answer}")
    if answer.get("found") is not True:
        return None
    try:
        x1, y1, x2, y2 = (float(answer[k]) for k in ("x1", "y1", "x2", "y2"))
    except (KeyError, TypeError, ValueError):
        raise camera.LocalizeError(f"LLM の枠を読めません: {answer}") from None
    if not (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h):
        raise camera.LocalizeError(f"LLM の枠 ({x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}) が画像に収まりません")
    return (cx1 + int(x1 / scale), cy1 + int(y1 / scale), cx1 + int(np.ceil(x2 / scale)), cy1 + int(np.ceil(y2 / scale)))


def detect_held(frames: list[dict], baseline: np.ndarray, roi: tuple = handeye.HELD_ROI, model: str = ""):
    """位置合わせ用: Claude の枠と深度から、爪に挟んだ大豆の 3D 位置を求める。
    戻り値は handeye.detect_held と同じ (結果, 重ね合わせ画像)。見つからなければ LocalizeError (vis 付き)。"""
    ir, intr = frames[-1]["ir"], frames[-1]
    depths = np.stack([f["depth"] for f in frames])
    changed, vis, crop_box = handeye.appeared_region(frames, baseline, roi)
    try:
        box = ask_held_box(ir, crop_box, model)
        if box is None:
            raise NotVisible("Claude は爪に挟んだ大豆が見えないと答えました")
        cv2.rectangle(vis, box[:2], box[2:], (0, 0, 255), 1)
        region = np.zeros(ir.shape, bool)
        region[box[1]:box[3], box[0]:box[2]] = True
        total = int(region.sum())
        region &= changed
        if region.sum() < max(camera.MIN_VALID_PIXELS, 0.4 * total):
            raise camera.LocalizeError("枠の中の多くが静止時からあった背景です")
        depth = handeye.median_depth(frames)
        region &= np.abs(depth - np.median(depth[region])) < HELD_DEPTH_BAND_M
        result = camera.point_from_region(depths, region, intr)
        size = max(box[2] - box[0], box[3] - box[1]) * result["xyz"][2] / intr["fx"]
        if not handeye.HELD_SIZE_M[0] <= size <= handeye.HELD_SIZE_M[1]:
            raise camera.LocalizeError(f"大きさ {size * 100:.0f}cm が範囲外です")
    except camera.LocalizeError as e:
        e.vis = vis
        raise
    cv2.rectangle(vis, box[:2], box[2:], (0, 255, 0), 2)
    cv2.circle(vis, (int(result["pixel"][0]), int(result["pixel"][1])), 4, (0, 0, 255), -1)
    return {**result, "score": None, "bbox": list(box), "size_m": round(float(size), 3)}, vis


def region_at(depth: np.ndarray, intr: dict, point: tuple[int, int], calib: dict) -> np.ndarray:
    """点を含む「周りの床より高い画素のまとまり」(bool, HxW)。depth: 複数フレームの中央値 [m]。"""
    h, w = depth.shape
    u, v = point
    vs, us = np.mgrid[0:h, 0:w]
    cam_x = (us - intr["ppx"]) / intr["fx"] * depth
    cam_y = (vs - intr["ppy"]) / intr["fy"] * depth
    row = np.array(calib["R"])[2]
    z = row[0] * cam_x + row[1] * cam_y + row[2] * depth + calib["t"][2]   # 土台座標の高さ
    valid = (depth > camera.Z_RANGE[0]) & (depth < camera.Z_RANGE[1])
    window = np.zeros(depth.shape, bool)
    window[max(v - FLOOR_WINDOW_PX, 0):v + FLOOR_WINDOW_PX + 1, max(u - FLOOR_WINDOW_PX, 0):u + FLOOR_WINDOW_PX + 1] = True
    if (window & valid).sum() < camera.MIN_VALID_PIXELS:
        raise camera.LocalizeError("点の周りの深度が不足しています")
    floor = float(np.median(z[window & valid]))   # 位置合わせの誤差を避けて、その場の床を基準にする
    raised = (valid & (z - floor > MIN_HEIGHT_M) & (z - floor < MAX_HEIGHT_M)).astype(np.uint8)
    raised = cv2.morphologyEx(raised, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    _, labels = cv2.connectedComponents(raised)
    near_v, near_u = np.nonzero(labels)
    if near_u.size:
        distance = np.hypot(near_u - u, near_v - v)
        i = int(np.argmin(distance))
        if distance[i] <= SNAP_PX:
            return labels == labels[near_v[i], near_u[i]]
    raise camera.LocalizeError(f"点 ({u}, {v}) の所に床より高い物がありません (平たすぎるか、点がずれています)")


def locate(frames: list[dict], point: tuple[int, int], calib: dict) -> dict:
    """点から 3D 位置を求める。戻り値は camera の検出結果と同じ形 (xyz はカメラ座標)。"""
    intr = frames[-1]
    depths = np.stack([f["depth"] for f in frames])
    try:
        region = region_at(handeye.median_depth(frames), intr, point, calib)
        result = camera.point_from_region(depths, region, intr, min_pixels=min(camera.MIN_VALID_PIXELS, int(region.sum() // 2)))
    except camera.LocalizeError:
        # 大豆は小さく、周りの床との高さの差が深度で出ないことが多い。点の視線と床の交点を位置にする
        xyz = handeye.floor_point_camera(point[0], point[1], intr, calib)
        if xyz is None:
            raise
        r = camera.SIZE_RANGE_M[1] / 2 * intr["fx"] / xyz[2]   # 床の交点は大きさを測れないので、最大寸法の半分の枠にする
        box = [int(point[0] - r), int(point[1] - r), int(point[0] + r), int(point[1] + r)]
        region = np.zeros(depths.shape[1:], bool)
        region[max(box[1], 0):box[3], max(box[0], 0):box[2]] = True
        return {"xyz": [round(float(c), 4) for c in xyz], "pixel": [float(point[0]), float(point[1])], "bbox": box,
                "size_m": None, "point": list(point), "region": region, "xyz_source": "floor_ray"}
    vs, us = np.nonzero(region)
    box = [int(us.min()), int(vs.min()), int(us.max()) + 1, int(vs.max()) + 1]
    size = max(box[2] - box[0], box[3] - box[1]) * result["xyz"][2] / intr["fx"]
    if not camera.SIZE_RANGE_M[0] <= size <= camera.SIZE_RANGE_M[1]:
        raise camera.LocalizeError(f"点の所の物の実寸 {size * 100:.0f}cm は大豆ではありません")
    return {**result, "bbox": box, "size_m": round(float(size), 4), "point": list(point), "region": region}


def localize(instruction: str = "", model: str = "", addr: str | None = None) -> tuple[dict, np.ndarray] | None:
    """いまの画像から Claude の点指定で床の上の大豆を測る。戻り値 (結果, 枠を描いた画像)。
    Claude が見えないと答えた/床の上でなければ None。測れなければ LocalizeError、カメラのずれは CalibrationError。"""
    calib = handeye.load()
    frames = camera.fetch_frames(camera.N_DEPTH_FRAMES, addr)
    handeye.check_camera(frames[-1]["ir"], frames[-1]["serial"], calib)
    point = ask_point(frames[-1].get("color", frames[-1]["ir"]), instruction, model)
    if point is None:
        return None
    result = locate(frames, point, calib)
    result.pop("region")
    base = handeye.camera_to_base(result["xyz"], calib)
    if not handeye.on_floor(base):
        return None
    shown = frames[-1].get("color", frames[-1]["ir"])
    vis = shown.copy() if shown.ndim == 3 else cv2.cvtColor(shown, cv2.COLOR_GRAY2BGR)
    cv2.rectangle(vis, tuple(result["bbox"][:2]), tuple(result["bbox"][2:]), (0, 255, 0), 2)
    cv2.circle(vis, (int(result["pixel"][0]), int(result["pixel"][1])), 4, (0, 0, 255), -1)
    cv2.imwrite(str(config.output_dir() / "localize.png"), vis)
    return {"detected": True, **result, "base_xyz": base, "source": "claude"}, vis
