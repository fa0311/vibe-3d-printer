"""jolly: Meta の Muse のマスコット「Jolly」(クリーム色のふわふわ) の置物。個人で飾るためのファンメイド。

どこから見ても丸い立体なので、v3d/blob.py で作る。輪郭と顔の位置は、持ち主がくれた正面の絵 (全身) から測った。
横や背面の絵は無いので、奥行きは斜めから見た絵や座っている絵を見て決めた。
寸法はすべて「頭のてっぺんから足の裏までの高さ H」に対する割合で持つ。

向き: 正面は -y、上は +z。立てたまま刷る (足の裏がベッド)。
"""

import cv2
import numpy as np

from v3d.blob import Clay, Column, Stencil, Tube

PREVIEW_COLOR = "#ead9bd"     # 確認用の絵の色 (クリーム色)

H = 80.0              # 頭のてっぺんから足の裏までの高さ (mm)
VOXEL = 0.25          # 形を計算する格子の細かさ (mm)

# ---- 体 (H に対する割合。持ち主がくれた正面の絵から測った) ----
# 頭と胴体はひとつながりの柱。頭は丸い玉で、首のくびれはほとんど無く、下へ行くほど太って、
# おなか (z = 0.33 あたり) がいちばん太い洋なし形。おなかは横にも前にもふくらみ、底も丸い。
# 太り方は「おなかを中心にした、なだらかな山」ひとつで決める (BELLY)。高さごとの数字を手で並べると、
# 点と点の間で曲がり方が急に変わって、おなかの表面に横向きの段が出た。
# おなかを別の玉にして胴体にくっつける作り方も、つなぎ目が輪の形に盛り上がったのでやめた
BODY_Z = (0.325, 0.760)                    # 柱の中心線の下端と上端 (その先は丸くすぼまる)
HEAD = dict(half_w=0.258, half_d=0.245, radius=0.240)      # 頭の半幅・奥行きの半分・てっぺんの丸みの半径
BELLY = dict(spread=0.20, half_w=0.028, half_d=0.022, forward=0.020, radius=-0.020)   # おなかで足す量と、山の広がり

# 腕: 肩から体の横に沿って下がる、太くて短い腕。体にくっついていて、手の先だけ少し離れる
ARM = dict(points=[(0.206, 0.0, 0.600), (0.284, -0.005, 0.460), (0.334, -0.012, 0.330), (0.342, -0.015, 0.230)],
           radii=[0.055, 0.068, 0.074, 0.074], squash=(1, 0.92, 1))

# 足: 短くて太い。付け根 (太もも) の方が太く、そのまま胴体の底につながる。足の裏は平らに切って、ベッドと机に接する面にする (前後に少し長くして、倒れにくくする)。
# 管の下の端を足の裏より少し上に置くので、足の裏の縁は面取りしたように少しすぼまる
LEG = dict(points=[(0.128, -0.010, 0.040), (0.128, -0.010, 0.120), (0.128, -0.010, 0.210)],
           radii=[0.094, 0.101, 0.125], squash=(1, 1.3, 1))

BLEND = dict(arm=0.035, leg=0.075)    # つなぎ目を丸める幅

# ---- 顔 (x は中心から、z は足の裏から。H に対する割合) ----
FACE = dict(center_z=0.782, half_w=0.189, half_h=0.137, power=2.5)   # 毛に囲まれた、つるっとした顔 (角の丸い横長)
EYE = ((0.097, 0.779), 0.020)                                        # 目 (左右): 中心と半径
MOUTH = dict(z=0.744, half_w=0.029, sag=0.014)                       # 口: 両端が上がった弧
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
    clay = Clay(bounds=((-0.48 * H, 0.48 * H), (-0.33 * H, 0.31 * H), (-0.03 * H, 1.03 * H)), voxel=voxel)
    scale = lambda values: np.array(values) * H  # noqa: E731
    heights = np.linspace(*BODY_Z, 16)
    belly = np.exp(-((heights - BODY_Z[0]) / BELLY["spread"]) ** 2)       # おなかで 1、頭で 0
    radii = HEAD["radius"] + BELLY["radius"] * belly
    clay.add(Column(scale(heights), scale(radii), (HEAD["half_w"] + BELLY["half_w"] * belly) / radii,
                    (HEAD["half_d"] + BELLY["half_d"] * belly) / radii, scale(-BELLY["forward"] * belly)))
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
        box = dict(lo=(-x_half, -0.33 * H, z_lo), hi=(x_half, front, z_hi))
        clay.press([(on_front(patch), patch.roofed(FACE_DEPTH))], **box)
        clay.press([(on_front(marks), marks.roofed(FEATURE_DEPTH))], **box)

    clay.cut_below(0.0)
    return clay


def build():
    """立てたまま刷る向き (足の裏がベッド)。"""
    return sculpt().mesh()
