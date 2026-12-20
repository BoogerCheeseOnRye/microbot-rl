"""Build the v0 bench-prototype 3D-print set for the one-module walker.

All dimensions in millimetres (STL units = mm).  The parts are sized around
four Pololu #2357 26:1 sub-micro planetary gearmotors (6 mm diameter, 16 mm
body, 2 mm D shaft) and keep the 25 mm ball / 86.6 mm spindle envelope.

    .venv/bin/python hardware/build_cad.py

Outputs:
    hardware/stl/*.stl        8 STL files = 10 printed pieces
    hardware/cad_report.json  bounds, volume, mass, watertight/body checks + fit
    hardware/preview.jpg      orthographic render of the exploded print set

The STLs are a first-pass bench-fit set.  They have not been printed or run
yet; see hardware/README.md for tolerance and test limits.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import trimesh
import trimesh.boolean as tb
from PIL import Image, ImageDraw, ImageFont
from trimesh.creation import box, cylinder, icosphere, revolve
from trimesh.transformations import rotation_matrix

ROOT = Path(__file__).resolve().parent
STL = ROOT / "stl"
STL.mkdir(exist_ok=True)

ENGINE = "manifold"
PA12_DENSITY = 1.01e-3   # g / mm^3


def union(meshes):
    return tb.union(list(meshes), engine=ENGINE)


def diff(a, b):
    return tb.difference([a, b], engine=ENGINE)


def inter(a, b):
    return tb.intersection([a, b], engine=ENGINE)


def cyl(radius, height, axis="z", center=(0, 0, 0), sections=48):
    m = cylinder(radius=radius, height=height, sections=sections)
    if axis == "x":
        m.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
    elif axis == "y":
        m.apply_transform(rotation_matrix(-math.pi / 2, [1, 0, 0]))
    m.apply_translation(center)
    return m


def bx(sx, sy, sz, center=(0, 0, 0)):
    m = box(extents=(sx, sy, sz))
    m.apply_translation(center)
    return m


def gear_mesh(name, teeth, thickness=1.6, module=0.5, bore=2.1, hub=None,
              sections=48):
    """Spur gear with straight radial teeth (printable approximation)."""
    rp = teeth * module / 2.0
    ro = rp + 0.45
    rr = rp - 0.55
    disk = cyl(rr + 0.05, thickness, "z", sections=sections)
    tooth_w = 0.66 * (module / 0.5)
    tooth_len = (ro - rr) + 0.25
    rm = rr + tooth_len / 2.0 - 0.125
    parts = [disk]
    for i in range(teeth):
        ang = 2.0 * math.pi * i / teeth
        t = box(extents=(tooth_w, tooth_len, thickness))
        t.apply_translation((0.0, rm, 0.0))
        t.apply_transform(rotation_matrix(ang, [0, 0, 1]))
        parts.append(t)
    g = union(parts)
    if hub is not None:
        hub_r, hub_len = hub
        h = cyl(hub_r, thickness + 2.0 * hub_len, "z")
        g = union([g, h])
    g = diff(g, cyl(bore / 2.0, thickness + 8.0, "z"))
    g.metadata["name"] = name
    return g


# ---------------------------------------------------------------------------
# 1. Ball shell halves: 25 mm outer, 23.6 mm inner, equatorial openings
# ---------------------------------------------------------------------------
def ball_halves():
    outer = icosphere(subdivisions=4, radius=12.5)
    inner = icosphere(subdivisions=4, radius=11.8)
    shell = diff(outer, inner)
    half_box = 40.0
    top = inter(shell, bx(half_box, half_box, half_box, (0, 0, half_box / 2)))
    bottom = inter(shell, bx(half_box, half_box, half_box, (0, 0, -half_box / 2)))

    cuts = []
    # +Y and -Y arm-neck slots at z = +1.1 and -1.1 (offsets clear the hubs)
    cuts.append(bx(4.4, 13.0, 3.4, (0, 8.4, 1.1)))     # +Y neck
    cuts.append(bx(4.4, 13.0, 3.4, (0, -8.4, -1.1)))   # -Y neck
    # +X and -X side windows for pitch motors / 23T gears
    cuts.append(bx(5.2, 20.0, 6.2, (10.6, 0, 0)))
    cuts.append(bx(5.2, 20.0, 6.2, (-10.6, 0, 0)))
    for m in cuts:
        top = diff(top, m)
        bottom = diff(bottom, m)
    # tether hole at the bottom pole (1.6 mm)
    bottom = diff(bottom, cyl(0.8, 6.0, "z", (0, 0, -11.5)))
    top.metadata["name"] = "ball_shell_top"
    bottom.metadata["name"] = "ball_shell_bottom"
    return top, bottom


# ---------------------------------------------------------------------------
# 2. Chassis core: two bearing plates, 4 posts, central column boss
# ---------------------------------------------------------------------------
def chassis_core():
    plate_b = bx(17.2, 8.0, 1.2, (0, 0, -3.0))      # z -3.6 .. -2.4
    plate_t = bx(17.2, 8.0, 1.2, (0, 0, 3.0))       # z +2.4 .. +3.6
    posts = []
    for sx in (-8.0, 8.0):
        for sy in (-3.3, 3.3):
            posts.append(bx(1.2, 1.2, 6.4, (sx, sy, 0)))
    boss = cyl(1.9, 7.2, "z")                         # OD 3.8, z +-3.6
    core = union([plate_b, plate_t, boss, *posts])
    # yaw motor seats at x = +-5, 6.1 mm bore
    for sx in (-5.0, 5.0):
        core = diff(core, cyl(3.05, 10.0, "z", (sx, 0, 0)))
    # central column bore 2.5 mm
    core = diff(core, cyl(1.05, 10.0, "z"))    # 2.1 mm bore for 2 mm yaw tube
    core.metadata["name"] = "chassis_core"
    return core


# ---------------------------------------------------------------------------
# 3. Gimbal: yaw collar, offset leg, pitch-motor saddle (identical x2)
#    Local frame: pitch axle at z=0, y=0; motor axis at y=7.75, z=0;
#    yaw collar at z=+3.4.  The -Y gimbal is the same part rotated 180 deg
#    about X, so its collar sits at z=-3.4 in local coordinates.
# ---------------------------------------------------------------------------
def gimbal():
    collar = cyl(2.5, 2.0, "z", (0, 0, 3.4))
    leg = bx(2.4, 7.0, 1.4, (0, 5.3, 3.6))            # y 1.8 .. 8.8, z 2.9 .. 4.3
    saddle = cyl(4.0, 4.4, "x", (0, 7.75, 0))         # OD 8, x +-2.2
    # pitch-axle bearing block at x=+3.3, tied to the collar by a post on the
    # side opposite the arm neck (mirrored when the part is rotated 180 deg)
    bearing = cyl(2.2, 1.8, "x", (3.3, 0, 0))         # OD 4.4, x 2.4 .. 4.2
    post = bx(2.3, 2.0, 1.6, (3.05, -1.6, 2.0))       # x 1.9..4.2, y -2.6..-0.6, z 1.2..2.8
    g = union([collar, leg, saddle, bearing, post])
    g = diff(g, cyl(3.15, 8.0, "x", (0, 7.75, 0)))    # 6.3 mm motor seat
    g = diff(g, cyl(1.05, 8.0, "x", (3.3, 0, 0)))     # 2.1 mm pitch-axle bore
    g = diff(g, cyl(1.05, 6.0, "z", (0, 0, 3.4)))     # yaw column bore 2.1 mm
    g.metadata["name"] = "gimbal"
    return g


# ---------------------------------------------------------------------------
# 4. Arm shell: pitch-axis clamp, neck, hollow spindle shell
#    Local frame: pitch axle along X through origin, arm extends +Y.
# ---------------------------------------------------------------------------
def arm_shell():
    # outer solid spindle (radius, axial y), then subtract the inner cavity so
    # the root stays open and the arm is a real hollow shell
    outer_p = np.array([
        [0.0, 12.8], [8.95, 12.8], [9.10, 16.1], [3.65, 41.5],
        [3.00, 42.6], [1.20, 43.15], [0.0, 43.32],
    ])
    inner_p = np.array([
        [0.0, 12.7], [7.95, 12.7], [8.00, 16.1], [2.55, 41.5], [0.0, 42.35],
    ])
    outer = revolve(outer_p, sections=64)
    inner = revolve(inner_p, sections=64)
    # revolve turns around Z; rotate -90 deg about X so the axis is +Y
    rot = rotation_matrix(-math.pi / 2, [1, 0, 0])
    outer.apply_transform(rot)
    inner.apply_transform(rot)
    rev = diff(outer, inner)
    neck = bx(3.2, 13.8, 3.2, (0, 6.9, 0))           # y 0.0 .. 13.8
    clamp = cyl(2.0, 3.6, "x")                        # OD 4 around pitch axle
    # two cross spokes tie the neck to the shell root wall
    spoke_x = bx(16.2, 1.4, 2.4, (0, 13.6, 0))
    spoke_z = bx(2.4, 1.4, 16.2, (0, 13.6, 0))
    arm = union([rev, neck, clamp, spoke_x, spoke_z])
    arm = diff(arm, cyl(1.05, 8.0, "x"))              # 2.1 mm pitch-axle bore
    arm.metadata["name"] = "arm_shell"
    return arm


def build_parts():
    top, bottom = ball_halves()
    parts = [
        ("ball_shell_top", top, "PA12 SLS"),
        ("ball_shell_bottom", bottom, "PA12 SLS"),
        ("chassis_core", chassis_core(), "PA12 SLS"),
        ("gimbal", gimbal(), "PA12 SLS"),
        ("arm_shell", arm_shell(), "PA12 SLS"),
        ("gear_pinion_8T", gear_mesh("gear_pinion_8T", 8, 1.6), "PA12 SLS"),
        ("gear_12T", gear_mesh("gear_12T", 12, 1.6), "PA12 SLS"),
        ("gear_23T", gear_mesh("gear_23T", 23, 1.6, hub=(3.0, 0.4)), "PA12 SLS"),
    ]
    return parts


# ---------------------------------------------------------------------------
# Assembly + reference motor envelopes (not printed, shown in the preview)
# ---------------------------------------------------------------------------
MOTOR_R = 3.0
MOTOR_L = 16.0


def assembly_placements():
    """Return list of (label, mesh, colour, visible) for the preview."""
    parts = dict((p[0], p[1].copy()) for p in build_parts())
    items = []

    def add(name, mesh, color, offset=(0, 0, 0)):
        m = mesh.copy()
        m.apply_translation(offset)
        items.append((name, m, color))

    # shell halves exploded up/down
    add("ball_shell_top", parts["ball_shell_top"], (180, 200, 220), (0, 0, 21.0))
    add("ball_shell_bottom", parts["ball_shell_bottom"], (150, 175, 200), (0, 0, -21.0))
    add("chassis_core", parts["chassis_core"], (90, 170, 210))
    # yaw motors (reference envelopes): +X motor output up, -X motor output down
    for k, (sx, zc) in enumerate(((5.0, -0.6), (-5.0, 0.6))):
        items.append(("yaw motor", cyl(MOTOR_R, MOTOR_L, "z", (sx, 0, zc), 32), (70, 74, 82)))
        pin_z = 8.2 if k == 0 else -8.2
        items.append(("pinion 8T", cyl(2.0, 1.6, "z", (sx, 0, pin_z), 24), (230, 180, 70)))
    # yaw gears on the column and coaxial column
    add("gear_12T", parts["gear_12T"], (240, 190, 80), (0, 0, 8.2))
    add("gear_12T", parts["gear_12T"], (240, 190, 80), (0, 0, -8.2))
    items.append(("outer tube", cyl(1.0, 8.0, "z", (0, 0, 5.6), 24), (200, 205, 212)))
    items.append(("inner shaft", cyl(0.55, 17.6, "z", (0, 0, 0), 24), (200, 205, 212)))
    # gimbals: +Y at z=+1.1; -Y rotated 180 about X and placed at z=-1.1
    g = parts["gimbal"].copy()
    g.apply_translation((0, 0, 1.1))
    items.append(("gimbal +Y", g, (120, 195, 170)))
    g2 = parts["gimbal"].copy()
    g2.apply_transform(rotation_matrix(math.pi, [1, 0, 0]))
    g2.apply_translation((0, 0, -1.1))
    items.append(("gimbal -Y", g2, (120, 195, 170)))
    # pitch motors and pinions, both on the +X side
    for sy, zc in ((7.75, 1.1), (-7.75, -1.1)):
        items.append(("pitch motor", cyl(MOTOR_R, MOTOR_L, "x", (0, sy, zc), 32), (70, 74, 82)))
        items.append(("pinion 8T", cyl(2.0, 1.6, "x", (8.6, sy, zc), 24), (230, 180, 70)))
        g23 = gear_mesh("g23", 23, 1.6, hub=(3.0, 0.4))
        g23.apply_transform(rotation_matrix(math.pi / 2, [0, 1, 0]))
        g23.apply_translation((8.9, 0, zc))
        items.append(("gear rack 23T", g23, (240, 190, 80)))
    # arms placed at z=+1.1 pointing +Y; -Y arm rotated 180 about Z at z=-1.1
    a1 = parts["arm_shell"].copy()
    a1.apply_translation((0, 0, 1.1))
    items.append(("arm_shell +Y", a1, (210, 170, 110)))
    a2 = parts["arm_shell"].copy()
    a2.apply_transform(rotation_matrix(math.pi, [0, 0, 1]))
    a2.apply_translation((0, 0, -1.1))
    items.append(("arm_shell -Y", a2, (210, 170, 110)))
    return items


def render_preview(path: Path, items, size=(1500, 980)):
    """Painter's-algorithm orthographic render with annotations."""
    W, H = size
    img = Image.new("RGB", size, (13, 18, 26))
    dr = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 17)
        small = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 13)
    except Exception:
        font = ImageFont.load_default()
        small = font

    # view from (+X, -Y, +Z), orthographic
    eye = np.array([0.95, -1.20, 0.72])
    eye /= np.linalg.norm(eye)
    up0 = np.array([0.0, 0.0, 1.0])
    right = np.cross(up0, eye)
    right /= np.linalg.norm(right)
    up = np.cross(eye, right)
    light = np.array([0.35, -0.55, 0.75])
    light /= np.linalg.norm(light)

    tris = []
    points_of = {}
    for name, mesh, color in items:
        v = mesh.vertices
        f = mesh.faces
        P = np.column_stack([v @ right, -(v @ up), v @ eye])
        points_of[name] = P
        for tri in f:
            p = P[tri]
            # face normal in camera space for shading
            n = np.cross(p[1] - p[0], p[2] - p[0])
            ln = np.linalg.norm(n)
            if ln < 1e-9:
                continue
            n /= ln
            if n[2] < 0:
                n = -n
            shade = 0.38 + 0.62 * max(0.0, float(n @ light))
            col = tuple(min(255, int(c * shade + 18)) for c in color)
            tris.append((float(p[:, 2].mean()), p[:, :2], col))
    tris.sort(key=lambda t: t[0])

    # fit the orthographic view into the canvas
    allp = np.vstack([p for p in points_of.values()])
    mn = allp[:, :2].min(axis=0)
    mx = allp[:, :2].max(axis=0)
    span = mx - mn
    scale = min((W - 260) / span[0], (H - 160) / span[1])
    cx = (mn[0] + mx[0]) / 2
    cy = (mn[1] + mx[1]) / 2
    ox, oy = W / 2 + 20, H / 2 + 25

    def to_px(q):
        return (ox + (q[0] - cx) * scale, oy + (q[1] - cy) * scale)

    for _, p, col in tris:
        dr.polygon([to_px(p[0]), to_px(p[1]), to_px(p[2])], fill=col)

    dr.text((24, 20), "microbot one-module v0 bench print set  (STL units mm, exploded shell)",
            fill=(223, 232, 244), font=font)
    dr.text((24, 46), "25 mm ball / 86.6 mm spindle / 4 x Pololu #2357 6D x 16L / coaxial yaw / 8T-12T and 8T-23T gears",
            fill=(127, 144, 166), font=small)

    # labels with leader lines to centroid of selected parts
    labels = [
        ("ball_shell_top", (180, 200, 220)),
        ("ball_shell_bottom", (150, 175, 200)),
        ("chassis_core", (90, 170, 210)),
        ("yaw motor", (70, 74, 82)),
        ("pinion 8T", (230, 180, 70)),
        ("gear_12T", (240, 190, 80)),
        ("gimbal +Y", (120, 195, 170)),
        ("pitch motor", (70, 74, 82)),
        ("gear rack 23T", (240, 190, 80)),
        ("arm_shell +Y", (210, 170, 110)),
        ("arm_shell -Y", (210, 170, 110)),
    ]
    used = {}
    rows = {"L": 0, "R": 0}
    for name, col in labels:
        if name not in points_of or name in used:
            continue
        P = points_of[name]
        c = P[:, :2].mean(axis=0)
        cpx = to_px(c)
        side = "L" if cpx[0] < W / 2 else "R"
        lx = 24 if side == "L" else W - 250
        ly = 88 + rows[side] * 34
        rows[side] += 1
        # use the extreme screen point so the line touches the part visibly
        idx = int(np.argmax(P[:, 0] if side == "R" else -P[:, 0]))
        px = to_px(P[idx, :2])
        used[name] = True
        dr.line([(lx + (145 if side == "L" else 0), ly + 10), px], fill=col, width=2)
        dr.ellipse([px[0] - 3, px[1] - 3, px[0] + 3, px[1] + 3], fill=col)
        dr.text((lx, ly), name, fill=(210, 220, 232), font=small)

    dr.text((24, H - 34), "First-pass CAD. Not printed or run. Motors are reference envelopes; see hardware/README.md.",
            fill=(127, 144, 166), font=small)
    if str(path).lower().endswith((".jpg", ".jpeg")):
        img.save(path, quality=88, optimize=True)
    else:
        img.save(path, optimize=True)


def fit_checks():
    checks = {}
    # yaw motor body envelope inside the 11.8 mm inner radius
    x = 5.0
    z = 0.6 + MOTOR_L / 2.0
    checks["yaw_motor_x"] = x
    checks["yaw_motor_body_max_r"] = round(math.sqrt((x + MOTOR_R) ** 2 + z ** 2), 2)
    checks["ball_inner_r"] = 11.8
    # pinion 8T (OD 5 mm -> r 2.5, 1.6 mm face) sits at z = 7.4 .. 9.0 nominal
    checks["yaw_pinion_z_span"] = [7.4, 9.0]
    checks["yaw_pinion_max_r"] = round(math.sqrt((x + 2.5) ** 2 + 9.0 ** 2), 2)
    # Pololu page: 9.3 mm motor + 7.1 mm gearbox = 16.4 mm body (the 6D x 16L
    # name is nominal).  Use the real body length for the go/no-go clearance.
    body_end = -0.6 + 16.4 / 2.0          # +7.6 mm (output end), -8.8 mm other end
    pin_top = body_end + 1.6              # pinion face 7.6 .. 9.2 mm
    checks["motor_body_length_nominal_mm"] = MOTOR_L
    checks["motor_body_length_actual_mm"] = 16.4
    checks["yaw_motor_body_max_r_actual"] = round(math.sqrt((x + MOTOR_R) ** 2 + 8.8 ** 2), 2)
    checks["yaw_pinion_max_r_actual"] = round(math.sqrt((x + 2.5) ** 2 + pin_top ** 2), 2)
    checks["radial_interference_actual_mm"] = round(
        max(checks["yaw_motor_body_max_r_actual"], checks["yaw_pinion_max_r_actual"]) - 11.8, 2)
    checks["yaw_gear_center_distance"] = round(math.hypot(x, 0), 2)
    checks["yaw_ratio"] = 12.0 / 8.0
    # pitch motor radial position outside the ball shell
    checks["pitch_motor_y"] = 7.75
    checks["pitch_gear_center_distance"] = 7.75
    checks["pitch_ratio"] = 23.0 / 8.0
    checks["pitch_motor_envelope_max_r"] = round(math.hypot(8.0, 7.75 + MOTOR_R), 2)
    checks["ball_outer_r"] = 12.5
    # torque at 5 V bench rail: 0.1 kgf cm at 6 V = 9.81 mN m, scaled 5/6
    stall = 0.1 * 98.0665 * 5.0 / 6.0
    checks["motor_stall_mNm_at_5V"] = round(stall, 2)
    checks["yaw_stall_mNm_at_output"] = round(stall * 1.5 * 0.8, 2)
    checks["pitch_stall_mNm_at_output"] = round(stall * (23.0 / 8.0) * 0.8, 2)
    checks["yaw_no_load_rad_s_at_5V"] = round((2500 * 5.0 / 6.0) * 2 * math.pi / 60 / 1.5, 1)
    checks["pitch_no_load_rad_s_at_5V"] = round((2500 * 5.0 / 6.0) * 2 * math.pi / 60 / (23.0 / 8.0), 1)
    return checks


def main():
    parts = build_parts()
    report = {"unit": "mm", "engine": ENGINE, "parts": {}, "fit": fit_checks()}
    total_mass = 0.0
    qty_map = {"gimbal": 2, "arm_shell": 2, "gear_pinion_8T": 4, "gear_12T": 2, "gear_23T": 2}
    for name, mesh, material in parts:
        qty = qty_map.get(name, 1)
        out = STL / f"{name}.stl"
        mesh.export(out)
        back = trimesh.load_mesh(out, process=True)
        bodies = back.split(only_watertight=False)
        vol = float(back.volume)
        mass = vol * PA12_DENSITY
        total_mass += mass * qty
        ext = (back.bounds[1] - back.bounds[0]).round(2).tolist()
        report["parts"][name] = {
            "file": f"stl/{name}.stl",
            "material": material,
            "watertight": bool(back.is_watertight),
            "winding_consistent": bool(back.is_winding_consistent),
            "bodies": len(bodies),
            "faces": int(len(back.faces)),
            "volume_mm3": round(vol, 1),
            "mass_g_each": round(mass, 3),
            "qty": qty,
            "bounds_min": back.bounds[0].round(2).tolist(),
            "bounds_max": back.bounds[1].round(2).tolist(),
            "extent_xyz_mm": ext,
        }
    report["printed_mass_g"] = round(total_mass, 2)
    # BOM balance to the 12.3 g simulation mass
    report["motor_mass_g"] = round(4 * 1.2, 2)
    report["electronics_estimate_g"] = 2.0
    report["ballast_needed_g"] = round(12.3 - total_mass - 4 * 1.2 - 2.0, 2)
    (ROOT / "cad_report.json").write_text(json.dumps(report, indent=2))
    items = assembly_placements()
    render_preview(ROOT / "preview.jpg", items)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
