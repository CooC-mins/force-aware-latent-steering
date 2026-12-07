#!/usr/bin/env python3
"""Probe: extract true contact pos/frame via raw memory pointer of broken accessors."""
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
    <body name="b2" pos="0.02 0.03 0.2">
      <joint type="free"/>
      <geom name="g2" type="sphere" size="0.05" mass="1"/>
    </body>
  </worldbody>
</mujoco>
"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(300):
    mujoco.mj_step(m, d)
print("ncon:", d.ncon)
c = d.contact[0]
fr = np.asarray(c.frame)
pos = np.asarray(c.pos)
print("pos interface:", pos.__array_interface__)
print("frame interface:", fr.__array_interface__)
pp = pos.__array_interface__['data'][0]
fp = fr.__array_interface__['data'][0]
print("pos ptr:", hex(pp), "frame ptr:", hex(fp), "diff:", fp - pp)
# expected: frame starts at pos+3 doubles = +24 bytes
raw_pos = np.ctypeslib.as_array((ctypes.c_double * 3).from_address(pp))
raw_frame = np.ctypeslib.as_array((ctypes.c_double * 9).from_address(fp))
print("raw pos:", np.array(raw_pos))
print("raw frame:", np.array(raw_frame).reshape(3,3))
res = np.zeros(6); mujoco.mj_contactForce(m, d, 0, res)
F = np.array(raw_frame).reshape(3,3)
print("res[:3]:", res[:3])
print("fw(T):", F.T @ res[:3])
print("normal frame[0]:", F[0], "norm:", np.linalg.norm(F[0]))
for i in range(d.ncon):
    ci = d.contact[i]
    pi = np.asarray(ci.pos).__array_interface__['data'][0]
    fi = np.asarray(ci.frame).__array_interface__['data'][0]
    print(f"c{i} ptr diff:", fi-pi)
