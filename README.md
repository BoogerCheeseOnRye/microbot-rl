# microbot-rl

Train magnetically self-assembling microbot modules in simulation, the way Microduck trains its walking policies: a physics env, PPO, checkpoints, rendered rollouts, and an ONNX export for the real robot.

Six 30 mm shards start scattered around a target lattice. Each one is driven by a single shared policy from its own local observations, and as pairs line up their magnetic faces they latch — the group then moves as one rigid structure.

Three skills, in the order they have to be learned:

1. Assemble (block6) — a flat structure on the floor.
2. Assemble vertically (tower6) — shards thrust up onto the cells above a finished row.
3. Walk (--task walk) — a docked line of shards releases its rear module.

Runs on CPU. No GPU required for six modules; see Scaling up for the GPU path.
