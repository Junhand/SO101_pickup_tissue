"""
detect.py — SAM3.1 (Mac 内で実行) で床の大豆を測り、腕の土台座標にする。
"""

from __future__ import annotations

import cv2
import numpy as np

from tissue_pickup import config
from tissue_pickup.vision import camera, handeye

SAM_MODEL = "mlx-community/sam3.1-bf16"   # 初回に Hugging Face から自動でダウンロードする
SAM_THRESHOLD = 0.15
_predictor = None


def predictor():
    global _predictor
    if _predictor is None:
        from mlx_vlm.models.sam3.generate import Sam3Predictor
        from mlx_vlm.models.sam3_1.processing_sam3_1 import Sam31Processor
        from mlx_vlm.utils import get_model_path, load_model

        model = load_model(get_model_path(SAM_MODEL))
        processor = Sam31Processor.from_pretrained(str(get_model_path(SAM_MODEL)))
        _predictor = Sam3Predictor(model, processor, score_threshold=SAM_THRESHOLD)
    return _predictor


def localize_tissue(near: list[float] | None = None, radius: float = 0.02) -> tuple[dict, np.ndarray | None]:
    """床の上の大豆を測る (背面の箱の中などは除く)。戻り値 (結果, 枠を描いた画像)。
    結果の base_xyz は腕の土台座標 [m] (x 前, y 左, z 上)。出せない理由は base_error。
    床に複数の大豆があるときは、スコアが最大の 1 粒。near を渡すと、その土台座標 (x, y) から radius 以内の大豆だけを対象にする。"""
    try:
        calib = handeye.load()
    except handeye.CalibrationError:
        calib = None
    accept = floor_point = None
    if calib is not None:
        def accept(c):
            base = handeye.camera_to_base(c["xyz"], calib)
            return handeye.on_floor(base) and (near is None or np.hypot(base[0] - near[0], base[1] - near[1]) <= radius)

        try:
            intr = camera.fetch_frame()   # 内部パラメータ (深度が使えない大豆は、視線と床の交点で位置を出す)
            floor_point = lambda u, v: handeye.floor_point_camera(u, v, intr, calib)  # noqa: E731
        except camera.LocalizeError as e:
            return {"detected": False, "error": str(e)}, None
    try:
        result, vis = camera.localize(predictor(), accept=accept, floor_point=floor_point)
    except camera.LocalizeError as e:
        return {"detected": False, "error": str(e)}, None
    base, base_error = None, None
    try:
        handeye.check_camera(camera.fetch_frame()["ir"], result["serial"], calib)
        base = handeye.camera_to_base(result["xyz"], calib)
    except (handeye.CalibrationError, camera.LocalizeError) as e:
        base_error = str(e)
    cv2.imwrite(str(config.output_dir() / "localize.png"), vis)
    return {"detected": True, **result, "base_xyz": base, "base_error": base_error}, vis


def floor_status(near: list[float] | None = None) -> tuple[str, str]:
    """掴んだ場所 (near) の床に大豆が残っているか。("clear" | "remains" | "unknown", 説明)。
    床の別の場所に残っている大豆は「残っている」に数えない (複数粒を順に掴むため)。"""
    r, _ = localize_tissue(near)
    if r["detected"]:
        return "remains", f"掴んだ場所に検出: base_xyz={r.get('base_xyz')}"
    if r["error"].startswith("条件に合う大豆がありません"):  # 検出はあるが全て床の外/別の場所
        return "clear", "掴んだ場所に大豆は検出されません"
    return "unknown", f"判定できません ({r['error'][:150]})"
