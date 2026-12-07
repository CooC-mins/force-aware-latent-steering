#!/usr/bin/env python3
"""Probe mujoco 2.3.5 MjContact binding internals to find raw-memory access (workaround for array accessor bug)."""
import mujoco
import numpy as np
import ctypes

xml = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="1 1 0.1"/>
    <body name="b1" pos="0 0 0.05">
      <joint type="free"/>
      <geom name="g1" type="box" size="0.05 0.05 0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(200):
    mujoco.mj_step(m, d)
c = d.contact[0]
print("MjContact attrs:", [a for a in dir(c) if not a.startswith('__')])
print("MjData ptr-ish attrs:", [a for a in dir(d) if a.startswith('_') and not a.startswith('__')])
# try to find raw pointer
for cand in ["_ptr", "_contact", "_raw", "_address", "_d", "_data"]:
    if hasattr(c, cand):
        print("c has", cand, getattr(c, cand))
for cand in ["_ptr", "_raw", "_address"]:
    if hasattr(d, cand):
        print("d has", cand)
# known mujoco 2.3.5 trick: d._ptr (ctypes pointer to mjData struct)?
try:
    print("d._ptr:", d._ptr)
except Exception as ex:
    print("no d._ptr:", ex)
