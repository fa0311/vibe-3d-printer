"""使っているところの絵 (out/in_use.png): 壁・棒・ドライヤーと一緒に、手前からと真横から。

    uv run python parts/dryer-holder/show.py
"""

import sys
from pathlib import Path

import pyvista as pv
from build123d import *

HERE = Path(__file__).parent
sys.path[:0] = [str(HERE), str(HERE.parent.parent)]
import part as m  # noqa: E402


def _mesh(shape, name: str) -> pv.PolyData:
    path = HERE / "out" / f"_{name}.stl"
    export_stl(shape, str(path), tolerance=0.05, angular_tolerance=0.2)
    return pv.read(path)


def main() -> None:
    (HERE / "out").mkdir(exist_ok=True)
    top = m.TOP - m.SEAT                       # 頭の下面の高さ
    things = [
        (m._use(), "holder", "#f2a03d", 1.0),
        (Pos(-40, m._bar_y(), 0) * Rot(0, 90, 0) * Cylinder(m.BAR_D / 2, 330), "bar", "#8f98a3", 1.0),
        (Pos(-40, -1.5, -60) * Box(330, 3, 330), "wall", "#b9b2a3", 1.0),
        (Pos(0, m.HANDLE_Y, top - 70) * Cylinder(m.HANDLE_D / 2, 140), "handle", "#dfe3e8", 1.0),
        (Pos(-5, m.HANDLE_Y, top + m.HEAD_D / 2) * Rot(0, 90, 0) * Cylinder(m.HEAD_D / 2, 95), "head", "#dfe3e8", 1.0),
        # 束ねたコード (直径 15 cm の輪を 3 巻き) をフックに掛けたところ
        (Pos(m.HOOK_SIDE * (m.WIDTH / 2 + m.HOOK_W / 2), m.PAD + 14, m.HOOK_Z + m.CORD_D * 1.2 - 75) * Rot(90, 0, 0)
         * Torus(75, m.CORD_D * 1.2), "cord", "#3a3a3a", 1.0),
    ]
    pl = pv.Plotter(off_screen=True, shape=(1, 2), window_size=[2000, 1000], border=False, lighting="three lights")
    pl.set_background("#f6f7f9")
    for col, (direction, label) in enumerate([((-0.55, 1.0, 0.3), "手前から"), ((1, 0, 0), "真横から (左が壁)")]):
        pl.subplot(0, col)
        for shape, name, color, opacity in things:
            pl.add_mesh(_mesh(shape, name), color=color, opacity=opacity, smooth_shading=True, split_sharp_edges=True,
                        specular=0.2, show_edges=False)
        if col == 1:
            pl.enable_parallel_projection()
        pl.camera.focal_point = (20, 50, -40)
        pl.camera.position = tuple(f + 600 * d for f, d in zip((20, 50, -40), direction))
        pl.camera.up = (0, 0, 1)
        pl.reset_camera()
        pl.camera.zoom(1.25)
    pl.enable_anti_aliasing("ssaa")
    pl.screenshot(str(HERE / "out" / "in_use.png"))


if __name__ == "__main__":
    main()
