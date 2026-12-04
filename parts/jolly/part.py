"""jolly: Meta の Muse のマスコット「Jolly」(クリーム色のふわふわ) の置物。個人で飾るためのファンメイド。

どこから見ても丸い立体なので、v3d/blob.py で作る。輪郭と顔の位置は、公式の正面の絵 (全身) から測った。
横や背面の絵は無いので、奥行きは斜めから見た絵 (手を振っている絵) を見て決めた。
寸法はすべて「頭のてっぺんから足の裏までの高さ H」に対する割合で持つ。

向き: 正面は -y、上は +z。立てたまま刷る (足の裏がベッド)。
"""

import cv2
import numpy as np

from v3d.blob import Clay, Drum, Stencil, Tube

PREVIEW_COLOR = "#ead9bd"     # 確認用の絵の色 (クリーム色)

H = 80.0              # 頭のてっぺんから足の裏までの高さ (mm)
VOXEL = 0.25          # 形を計算する格子の細かさ (mm)

# ---- 体 (H に対する割合。正面の絵から測った) ----
# 頭と胴体はひとつながりの太い筒。横の壁はほぼまっすぐで、裾が少しだけ広い。頭のてっぺんは平たい丸
BODY = dict(radius=0.290, z0=0.135, z1=1.0, round_top=0.170, round_bottom=0.140, depth=0.84, dome=0.020,
            flare=[(0.10, 1.00), (0.27, 1.045), (0.70, 1.00), (1.00, 0.99)])

# 腕: 肩 (胴体の中) から外へ開きながら下がる。手の先は胴体から少し離れてぶら下がる
ARM = dict(points=[(0.245, 0.0, 0.615), (0.310, 0.0, 0.500), (0.362, 0.0, 0.360), (0.384, 0.0, 0.222)],
           radii=[0.050, 0.055, 0.060, 0.062])

# 足: 短くて太い。足の裏は平らに切って、ベッドと机に接する面にする (前後に少し長くして、倒れにくくする)。
# 管の下の端を足の裏より少し上に置くので、足の裏の縁は面取りしたように少しすぼまる
LEG = dict(points=[(0.140, 0.0, 0.040), (0.140, 0.0, 0.220)], radii=[0.102, 0.102], squash=(1, 1.3, 1))

BLEND = dict(arm=0.030, leg=0.050)    # つなぎ目を丸める幅

# ---- 顔 (x は中心から、z は足の裏から。H に対する割合) ----
FACE = dict(center_z=0.815, half_w=0.205, half_h=0.135, power=2.6)   # 毛に囲まれた、つるっとした顔 (角の丸い横長)
EYE = ((0.102, 0.815), 0.021)                                        # 目 (左右): 中心と半径
MOUTH = dict(z=0.776, half_w=0.033, sag=0.017)                       # 口: 両端が上がった弧
# 1 色なので、顔は毛より一段へこませ、目と口はさらに深い穴にする (狭くて深い所は影で黒く見える)
FACE_DEPTH = 1.0              # 顔のへこみ (mm)
FEATURE_DEPTH = 1.8           # 目・口の深さ (mm。へこませた顔の面から)
MOUTH_WIDTH = 1.2             # 口の線の太さ (mm)。0.4 mm ノズルで刷れる下限は 1.0
FACE_PX = 0.02                # 顔の模様を描く細かさ (mm / 画素)

# 立てたまま刷る。手の下と股の下は宙に浮くので、支え (サポート) が要る (parts/suica-bunny と同じ設定)。
PRINT = {
    "process": "0.16mm Optimal",          # 丸い面の段々を目立たなくする
    "settings": {
        "enable_support": 1,
        "support_type": "normal(auto)",       # ベッドからまっすぐ立つ柱
        "support_on_build_plate_only": 1,
        "brim_type": "outer_only",            # 足の裏だけで立つので、はがれ止めのつばを付ける
        "seam_position": "back",              # 層の継ぎ目の筋を背中側に寄せる
    },
}


def _mirror(spec: dict) -> list[Tube]:
    """左右の対になった管 (x の符号だけ逆)。"""
    out = []
    for sign in (1, -1):
        points = [(sign * x, y, z) for x, y, z in spec["points"]]
        out.append(Tube(np.array(points) * H, np.array(spec["radii"]) * H, squash=spec.get("squash", (1, 1, 1))))
    return out


def _face():
    """顔の模様 (顔のへこみ, 目と口) を、正面から見た絵として描く。"""
    f = FACE
    x_half, z_lo, z_hi = f["half_w"] + 0.03, f["center_z"] - f["half_h"] - 0.03, f["center_z"] + f["half_h"] + 0.03
    w, h = int(2 * x_half * H / FACE_PX), int((z_hi - z_lo) * H / FACE_PX)
    center = (w / 2, h + z_lo * H / FACE_PX)          # 画像のこの画素が (x=0, z=0)

    def px(x, z):
        return int(round(center[0] + x * H / FACE_PX)), int(round(center[1] - z * H / FACE_PX))

    t = np.linspace(0, 2 * np.pi, 361)
    e = 2 / f["power"]
    outline = [px(f["half_w"] * np.sign(np.cos(a)) * abs(np.cos(a)) ** e,
                  f["center_z"] + f["half_h"] * np.sign(np.sin(a)) * abs(np.sin(a)) ** e) for a in t]
    patch = np.zeros((h, w), np.uint8)
    cv2.fillPoly(patch, [np.array(outline, np.int32)], 255)

    marks = np.zeros((h, w), np.uint8)
    (ex, ez), er = EYE
    for sign in (1, -1):
        cv2.circle(marks, px(sign * ex, ez), int(round(er * H / FACE_PX)), 255, cv2.FILLED)
    m = MOUTH
    xs = np.linspace(-m["half_w"], m["half_w"], 41)
    smile = [px(x, m["z"] - m["sag"] * (1 - (x / m["half_w"]) ** 2)) for x in xs]
    r = int(round(MOUTH_WIDTH / 2 / FACE_PX))
    cv2.polylines(marks, [np.array(smile, np.int32)], False, 255, 2 * r, cv2.LINE_AA)
    for end in (smile[0], smile[-1]):                 # 線の両端を丸める
        cv2.circle(marks, end, r, 255, cv2.FILLED)
    marks = np.where(marks > 127, 255, 0).astype(np.uint8)

    at = (0.0, 0.0)
    return Stencil(patch, FACE_PX, center, at), Stencil(marks, FACE_PX, center, at), (x_half * H, z_lo * H, z_hi * H)


def sculpt(voxel: float = VOXEL, face: bool = True) -> Clay:
    """形を作る (メッシュにする手前まで)。輪郭を絵と見比べるときにも使う。"""
    clay = Clay(bounds=((-0.48 * H, 0.48 * H), (-0.28 * H, 0.28 * H), (-0.03 * H, 1.03 * H)), voxel=voxel)
    b = BODY
    clay.add(Drum(b["radius"] * H, b["z0"] * H, b["z1"] * H, b["round_top"] * H, b["round_bottom"] * H,
                  depth=b["depth"], dome=b["dome"] * H, flare=[(z * H, s) for z, s in b["flare"]]))
    for name, spec in (("leg", LEG), ("arm", ARM)):
        for tube in _mirror(spec):
            clay.add(tube, blend=BLEND[name] * H)

    if face:
        patch, marks, (x_half, z_lo, z_hi) = _face()
        front = -0.02 * H

        def on_front(stencil):
            return lambda x, y, z: np.minimum(stencil.inside(x, z), front - y)

        # 穴の天井は 45° の斜面にする (水平だと、スライサーが顔の穴の中に支えを立ててしまう)
        # 目と口は、へこませた顔の面からさらに掘る (2 回に分けて押すと、2 回目の深さは 1 回目の面から測られる)。
        # 口は線が細い (高さ 1.2 mm) ので、天井を斜めにすると深さも 1.2 mm までしか取れない
        box = dict(lo=(-x_half, -0.28 * H, z_lo), hi=(x_half, front, z_hi))
        clay.press([(on_front(patch), patch.roofed(FACE_DEPTH))], **box)
        clay.press([(on_front(marks), marks.roofed(FEATURE_DEPTH))], **box)

    clay.cut_below(0.0)
    return clay


def build():
    """立てたまま刷る向き (足の裏がベッド)。"""
    return sculpt().mesh()
