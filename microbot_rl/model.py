"""MJCF generation for the microbot scene.

Each module is a 4-DOF shard: slide-x, slide-y, slide-z and hinge-yaw.  That is
the smallest set that gives it the mobility the film's microbots have -- it can
translate in every direction and spin about the vertical, while staying
axis-aligned so the lattice is exact.

Unlike the earlier planar model, **contacts are on**: the floor collides with
the shards and shards collide with each other, so nothing can pass through
anything.  Latched pairs are held by *welds* (one equality per pair, inactive
until the pair docks), which means a docked cluster is a real rigid assembly
sitting on the floor under gravity rather than a pose written by the
environment.

Contact masking: modules in the same latched cluster must not fight the weld, so
every cluster gets its own `contype` bit and a module's `conaffinity` excludes
its own bit (see ``env._update_contact_masks``).  Everything else collides.
"""

from __future__ import annotations

from .config import EnvConfig

FLOOR_BIT = 16   # bit 16 is the floor; module groups use bits 0..15


def build_xml(cfg: EnvConfig, n: int) -> str:
    half = cfg.module_size / 2.0
    half_z = cfg.module_height / 2.0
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
    <geom type="box" friction="{cfg.floor_friction} 0.005 0.0001"
          solref="0.004 1" solimp="0.95 0.99 0.001"/>
  </default>
  <worldbody>
    <light name="key" pos="0.2 -0.2 0.8" dir="-0.2 0.2 -1" diffuse="0.8 0.85 1"/>
    <camera name="top" pos="0 0 0.55" xyaxes="1 0 0 0 1 0" fovy="32"/>
    <geom name="floor" type="plane" size="1 1 0.1" rgba="0.05 0.06 0.08 1"
          friction="{cfg.floor_friction} 0.005 0.0001"
          contype="{1 << FLOOR_BIT}" conaffinity="2147483647"/>
"""
    )

    for i in range(n):
        # body origin sits one half-height up, so qpos z = height of the shard's
        # underside above the floor (z = 0 is resting on the ground).  The body is a
        # flat plate: 30 mm across, 12.6 mm thick, like the bot it draws.
        add(
            f"""    <body name="m{i}" pos="0 0 {half_z}">
      <joint name="m{i}_x" type="slide" axis="1 0 0"/>
      <joint name="m{i}_y" type="slide" axis="0 1 0"/>
      <joint name="m{i}_z" type="slide" axis="0 0 1" damping="0.05"/>
      <joint name="m{i}_yaw" type="hinge" axis="0 0 1" damping="0.00002"
             armature="0.000004"/>
      <geom name="m{i}_g" type="box" size="{half} {half} {half_z}"
            density="{cfg.module_density}" rgba="0.12 0.13 0.17 1"
            friction="{cfg.bond_friction} 0.005 0.0001"
            contype="1" conaffinity="1"/>
    </body>
"""
        )

    add("  </worldbody>\n  <equality>\n")
    for i in range(n):
        for j in range(i + 1, n):
            add(
                f'    <weld name="w{i}_{j}" body1="m{i}" body2="m{j}" active="false"\n'
                f'          solref="0.004 1" solimp="0.95 0.99 0.001"/>\n'
            )
    add("  </equality>\n</mujoco>\n")
    return "".join(parts)
