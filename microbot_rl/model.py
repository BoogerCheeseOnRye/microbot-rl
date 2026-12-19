"""MJCF generation for the microbot scene.

Each module is a 4-DOF ball cell: slide-x, slide-y, slide-z and hinge-yaw.  That
is the smallest set that gives it the mobility the film's microbots have -- it can
translate in every direction and spin about the vertical, while staying
axis-aligned so the lattice is exact.  The collision shape is the central sphere
itself: a 25 mm ball (build baseline), the diameter of the connector, so two docked balls touch
exactly at one pitch in x, y and z and a ball never wedges on a neighbour's edge.

Unlike the earlier planar model, **contacts are on**: the floor collides with
the cells and cells collide with each other, so nothing can pass through
anything.  Latched pairs are held by *welds* (one equality per latch, inactive
until the pair docks), which means a docked cluster is a real rigid assembly
sitting on the floor under gravity rather than a pose written by the environment.

Scaling: the model gets one weld constraint per dockable lattice link, not one
per body pair, so the constraint count grows as O(n) instead of O(n^2).  The
model is built with placeholder bodies on those weld slots; the environment
binds each slot to the right module pair when it assigns modules to slots (see
``env._bind_welds``).  Contacts stay on for every pair, welded or not: welded
members touch at exactly one pitch and their zero-penetration contact does not
fight the weld, which keeps the plant free of the old per-cluster bitmask cap.
"""

from __future__ import annotations

from .config import EnvConfig


def build_xml(cfg: EnvConfig, n: int, n_welds: int | None = None) -> str:
    half = cfg.module_size / 2.0
    half_z = cfg.module_height / 2.0
    if n_welds is None:
        from .lattice import Lattice

        n_welds = len(Lattice(cfg.shape, cfg.pitch, cfg.module_height).adjacent)
    parts: list[str] = []
    add = parts.append

    add(
        f"""<mujoco model="microbot_assembly">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{cfg.dt}" gravity="0 0 -9.81" integrator="implicitfast"
          iterations="80" cone="elliptic" impratio="10"/>
  <visual>
    <global offwidth="900" offheight="900"/>
    <quality shadowsize="2048"/>
  </visual>
  <default>
    <joint type="slide" damping="0.004" armature="0.00002"/>
    <geom type="sphere" friction="{cfg.floor_friction} 0.005 0.0001"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <light name="key" pos="0.2 -0.2 0.8" dir="-0.2 0.2 -1" diffuse="0.8 0.85 1"/>
    <camera name="top" pos="0 0 0.55" xyaxes="1 0 0 0 1 0" fovy="32"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.05 0.06 0.08 1"
          friction="{cfg.floor_friction} 0.005 0.0001"
          contype="1" conaffinity="2147483647"/>
"""
    )

    for i in range(n):
        # body origin sits one radius up, so qpos z = height of the ball's
        # underside above the floor (z = 0 is resting on the ground).  The ball
        # is the connector: balls touch at exactly one pitch in x, y and z.
        add(
            f"""    <body name="m{i}" pos="0 0 {half_z}">
      <joint name="m{i}_x" type="slide" axis="1 0 0"/>
      <joint name="m{i}_y" type="slide" axis="0 1 0"/>
      <joint name="m{i}_z" type="slide" axis="0 0 1" damping="0.05"/>
      <joint name="m{i}_yaw" type="hinge" axis="0 0 1" damping="0.00002"
             armature="0.0000001"/>
      <geom name="m{i}_g" type="sphere" size="{half}"
            density="{cfg.module_density}" rgba="0.12 0.13 0.17 1"
            friction="{cfg.bond_friction} 0.005 0.0001"
            contype="1" conaffinity="1"/>
    </body>
"""
        )

    if n_welds > 0 and n >= 2:
        add("  </worldbody>\n  <equality>\n")
        for k in range(n_welds):
            # placeholder pair; env._bind_welds points the slot at the real pair
            add(
                f'    <weld name="w{k}" body1="m0" body2="m1" active="false"\n'
                f'          solref="0.004 1" solimp="0.95 0.99 0.001"/>\n'
            )
        add("  </equality>\n</mujoco>\n")
    else:
        add("  </worldbody>\n</mujoco>\n")
    return "".join(parts)
