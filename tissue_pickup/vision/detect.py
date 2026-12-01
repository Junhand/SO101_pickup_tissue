"""
detect.py — SAM3.1 (Mac 内で実行) で床のティッシュを測り、腕の土台座標にする。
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


def localize_tissue() -> tuple[dict, np.ndarray | None]:
    """床の上のティッシュを測る (背面の箱の中などは除く)。戻り値 (結果, 枠を描いた画像)。
    結果の base_xyz は腕の土台座標 [m] (x 前, y 左, z 上)。出せない理由は base_error。"""
    try:
        calib = handeye.load()
        accept = lambda c: handeye.on_floor(handeye.camera_to_base(c["xyz"], calib))  # noqa: E731
    except handeye.CalibrationError:
        accept = None
    try:
        result, vis = camera.localize(predictor(), accept=accept)
    except camera.LocalizeError as e:
        return {"detected": False, "error": str(e)}, None
    base, base_error = None, None
    try:
        calib = handeye.load()
        handeye.check_camera(camera.fetch_frame()["ir"], result["serial"], calib)
        base = handeye.camera_to_base(result["xyz"], calib)
    except (handeye.CalibrationError, camera.LocalizeError) as e:
        base_error = str(e)
    cv2.imwrite(str(config.output_dir() / "localize.png"), vis)
    return {"detected": True, **result, "base_xyz": base, "base_error": base_error}, vis


def floor_status() -> tuple[str, str]:
    """床の上にティッシュが残っているか。("clear" | "remains" | "unknown", 説明)。"""
    r, _ = localize_tissue()
    if r["detected"]:
        return "remains", f"床の上に検出: base_xyz={r.get('base_xyz')}"
    if r["error"].startswith("条件に合うティッシュがありません"):  # 検出はあるが全て床の外
        return "clear", "床の上にティッシュは検出されません"
    return "unknown", f"判定できません ({r['error'][:150]})"
