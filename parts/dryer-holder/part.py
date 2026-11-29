"""dryer-holder: 洗面台のタオル掛けの棒に載せる、ドライヤー (Xiaomi Mijia の高速ドライヤー) の受け。

棒に上からかぶせて載せるだけで、壁には固定しない。持ち手を前の開いた U 字に入れると、頭 (筒) が
U 字の上のくぼみに載る。重みで受けが前へ回ろうとするのを、棒の下で壁に当たる背板が止める。
横に、束ねたコードを掛けるフックが付く。

寸法は「使うときの向き」で書く: x = 棒に沿って (壁に向かって左が +)、y = 壁から手前、z = 上。壁は y = 0、棒の中心が z = 0。
刷るときは壁側の面 (背板) をベッドに置き、手前 (y) を上にする。横に寝かせたような形で刷るので、
U 字は上に開いた谷、棒の穴の天井は 45° の斜面になり、支えがいらない。
"""

import math

from build123d import *

from v3d import fit

# ---- 実測 (mm。持ち主のノギス。出どころは README.md) ----
BAR_D = 18.9          # タオル掛けの棒の太さ
BAR_GAP = 42.4        # 棒の裏と壁のすき間 (内側ジョウ。測りにくく、精度は低い)
HANDLE_D = 38.5       # 持ち手の太さ (頭のすぐ下。3 cm 下で 38.0)
HEAD_D = 70.2         # 頭 (筒) の太さ
CORD_D = 7.8          # コードの太さ (長さは 1.5 m ほど。太くて曲がりにくい)

# ---- 棒に載る所 ----
GAP = BAR_GAP + 0.2                         # 内側ジョウの読みは 0.2 mm ほど小さく出るので、その分を足す
BAR_R = BAR_D / 2 + fit.CLEAR_SLIDE         # 棒の穴の半径
SADDLE = 7.0          # 棒の上に載る板の厚み。重みを全部ここで受け、層がはがれる向きに力がかかるので厚め (1 回目は 4.5)
TOP = BAR_R + SADDLE  # 受けの上面の高さ

# ---- 背板と脚 (壁に当たって、前へ回るのを止める) ----
PAD = 4.0             # 背板の厚み
PAD_DROP = 50.0       # 背板が棒の中心より下へ伸びる長さ (長いほど壁を押す力が小さい)
ROOF = 8.0            # 背板と棒の所をつなぐ、上の板の厚み
GUSSET = 14.0         # 背板と上の板の角の補強 (三角)。フックに掛けたコードの束が通る高さより上で終える。
                      # 1 回目は背板の下の端から棒の裏まで斜めの脚を渡して、コードの束が脚に当たって掛からなかった

# ---- 持ち手の入る U 字 ----
SLOT = HANDLE_D + 2.5                       # U 字の幅。持ち手は少し細くなるだけなので、ゆるめ
PRONG = 8.0           # U 字の左右の腕の幅。手前の縁を高くしたので、腕も太くした (1 回目は 6)
WIDTH = SLOT + 2 * PRONG                    # 本体の幅 (x)
NECK = 6.5            # 棒の穴と U 字の間の肉
HANDLE_Y = GAP + BAR_D / 2 + BAR_R + NECK + SLOT / 2   # 持ち手の中心 (壁からの距離)
FLOOR = SADDLE - 3.5 + BAR_R                # くぼみの底 (頭の下面) の高さ
SEAT_BACK = 16.0      # くぼみの深さ、壁側。1 回目は前後とも 3.5 mm で「浅すぎて頭が落ちそう」と言われた
SEAT_FRONT = 22.0     # くぼみの深さ、手前側。「特に手前側の高さ」を、と言われて高くした
SEAT_R = HEAD_D / 2 + 0.4
RAMP = 45.0           # 手前の縁は、この角度より先を筒に沿わせず、まっすぐな斜面にする (刷るときに下を向く面なので)
LIP = 2.0             # くぼみの縁の、平らな所の幅
LEAD = 2.0            # U 字の上の縁を一段広げる幅と深さ (持ち手の付け根の丸みを逃がす)

# ---- コードを掛けるフック ----
HOOK_W = 28.0         # フックの幅 (x)。太いコードの束が食い込まないよう広め
HOOK_T = 8.0          # フックの腕の厚み
HOOK_Z = -38.0        # フックの腕の上面の高さ。棒の下面との間を、コードが楽に通る
HOOK_END = 38.0       # フックの先 (壁からの距離)。棒の裏より手前に出すと、上からかぶせるときに棒に当たる
HOOK_TIP = 12.0       # 先の反りの高さ。硬いコードがはね出ないよう高め (1 回目は 8)
HOOK_SIDE = -1        # フックの出る側: -1 = 壁に向かって右、1 = 左

FOOT = 0.4            # ベッドに付く面の縁の面取り (上下の長い 2 辺)

PREVIEW_COLOR = "#e8e8e8"

PRINT = {
    "process": "0.20mm Standard",
    "settings": {"wall_loops": 3, "sparse_infill_density": "20%"},
}


def _bar_y() -> float:
    return GAP + BAR_D / 2


def _foot(z: float):
    """背板の端 (ベッドに付く面の縁) の面取り。上の端と下の端で、点の並ぶ順が逆になる。"""
    inward = FOOT if z < 0 else -FOOT
    pair = [(0, z + inward), (FOOT, z)]
    return pair if z < 0 else pair[::-1]


def _seat_z() -> float:
    """頭が載るくぼみの、筒の中心の高さ。"""
    return FLOOR + SEAT_R


def _ramp(r: float):
    """くぼみの手前で、筒の面がまっすぐな斜面に変わる点 (y, z)。"""
    a = math.radians(RAMP)
    return HANDLE_Y + r * math.sin(a), _seat_z() - r * math.cos(a)


def _tip() -> float:
    """腕の先 (壁からの距離)。斜面が SEAT_FRONT の高さに届く所に、平らな縁を足す。"""
    y, z = _ramp(SEAT_R)
    return y + (FLOOR + SEAT_FRONT - z) / math.tan(math.radians(RAMP)) + LIP


def _side_profile():
    """本体を横から見た形 (y, z)。反時計回り。刷るときに下を向く面は、どれも 45° より立っている。"""
    yb, r = _bar_y(), BAR_R
    back = yb - r                              # 棒の穴の壁側の面
    under = TOP - ROOF                         # 上の板の下面
    top = FLOOR + SEAT_BACK                    # くぼみの壁側の縁の高さ
    chord = math.sqrt(SEAT_R ** 2 - (SEAT_R - SEAT_BACK) ** 2)
    rise = HANDLE_Y - chord - LIP              # 持ち上げた上面が始まる所
    return [*_foot(-PAD_DROP), (PAD, -PAD_DROP), (PAD, under - GUSSET), (PAD + GUSSET, under),
            (back - under, under), (back, 0),  # 棒の裏に当たる所。下面は 45° で上の板へ戻る
            (_tip(), 0), (_tip(), FLOOR + SEAT_FRONT), (HANDLE_Y, FLOOR + SEAT_FRONT), (HANDLE_Y, top),
            (rise, top), (rise - (top - TOP), TOP), *_foot(TOP)]


def _bar_cut():
    """棒の通る穴。手前の面は、刷るときに天井になるので 45° の斜面にする。"""
    yb, r = _bar_y(), BAR_R
    c = r * math.cos(math.radians(45))
    return [(yb, 0), (yb + r * math.sqrt(2), 0), (yb + c, c)]


def _hook_profile():
    """フックの所を横から見た形 (y, z)。先の反りの下面は 45°。"""
    z1, z0 = HOOK_Z, HOOK_Z - HOOK_T
    return [*_foot(-PAD_DROP), (PAD, -PAD_DROP), (PAD, z0), (HOOK_END, z0), (HOOK_END, z1 + HOOK_TIP),
            (HOOK_END - 6, z1 + HOOK_TIP), (HOOK_END - 6 - HOOK_TIP, z1), (PAD, z1), (PAD, TOP), *_foot(TOP)]


def _prism(points, x0: float, x1: float):
    with BuildPart() as p:
        with BuildSketch(Plane.YZ.offset(x0)):
            Polygon(*points, align=None)
        extrude(amount=x1 - x0)
    return p.part


def _use():
    """使うときの向きの形。"""
    half = WIDTH / 2
    body = _prism(_side_profile(), -half, half)
    body -= _prism(_bar_cut(), -half, half)
    body -= Pos(0, _bar_y(), 0) * Rot(0, 90, 0) * Cylinder(BAR_R, WIDTH + 2)

    # 持ち手の入る U 字 (上から下まで抜く)
    high = FLOOR + SEAT_FRONT + 1

    def slot(grow: float):
        r = SLOT / 2 + grow
        return extrude(Pos(0, HANDLE_Y) * Circle(r) + Pos(0, HANDLE_Y + 50) * Rectangle(2 * r, 100), amount=high)

    def seat(grow: float):
        """頭が載るくぼみ (筒は棒と平行)。手前は筒の面から 45° の斜面へ続く。"""
        r = SEAT_R + grow
        (y, z), c = _ramp(r), _seat_z()
        d = 80 * math.cos(math.radians(RAMP)), 80 * math.sin(math.radians(RAMP))
        wedge = _prism([(HANDLE_Y, c), (y, z), (y + d[0], z + d[1]), (HANDLE_Y, c + 120)], -half - 1, half + 1)
        return Pos(0, HANDLE_Y, c) * Rot(0, 90, 0) * Cylinder(r, WIDTH + 2) + wedge

    body -= slot(0)
    body -= seat(0)
    body -= slot(LEAD) & seat(LEAD)            # U 字の上の縁を一段広げる

    x0, x1 = (half, half + HOOK_W) if HOOK_SIDE > 0 else (-half - HOOK_W, -half)
    return body + _prism(_hook_profile(), x0, x1)


def build():
    """刷る向き: 壁側の面を下、手前を上。"""
    return Rot(90, 0, 0) * _use()


def assembly():
    """棒・壁・ドライヤー (おおよその形) と一緒に、使うときの向きで。"""
    holder = _use()
    bar = Pos(0, _bar_y(), 0) * Rot(0, 90, 0) * Cylinder(BAR_D / 2, 260)
    wall = Pos(0, -1, -40) * Box(260, 2, 260)
    handle = Pos(0, HANDLE_Y, _seat_z() - SEAT_R - 75) * Cylinder(HANDLE_D / 2, 150)
    head = Pos(8, HANDLE_Y, _seat_z()) * Rot(0, 90, 0) * Cylinder(HEAD_D / 2, 90)
    return Compound(children=[holder, bar, wall, handle, head])
