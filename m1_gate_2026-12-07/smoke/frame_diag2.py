import numpy as np, mujoco, sys
print("mujoco:", mujoco.__version__, "python:", sys.executable)
xml = """
<mujoco><worldbody>
<geom name="floor" type="plane" size="5 5 0.1"/>
<body name="box" pos="0 0 0.5">
  <freejoint/>
  <geom name="boxg" type="box" size="0.1 0.1 0.1" mass="1"/>
</body></worldbody></mujoco>"""
m = mujoco.MjModel.from_xml_string(xml)
d = mujoco.MjData(m)
for _ in range(300):
    mujoco.mj_step(m, d)
print("ncon:", d.ncon, "type(d.contact):", type(d.contact))
c0 = d.contact[0]
print("type(c0):", type(c0))
print("dist:", c0.dist, "pos:", np.array(c0.pos), "frame:", np.array(c0.frame).reshape(3,3))
print("dim:", c0.dim, "geom1:", c0.geom1, "geom2:", c0.geom2, "mu:", c0.mu, "friction:", np.array(c0.friction))
# bulk access
try:
    print("bulk frame shape:", np.asarray(d.contact.frame).shape)
    print("bulk frame[0]:", np.asarray(d.contact.frame)[0].reshape(3,3))
    print("bulk pos[0]:", np.asarray(d.contact.pos)[0])
except Exception as e:
    print("bulk access failed:", e)
# low-level: expected contact pos z ~0.4 (box bottom), normal +z
# check underlying raw buffer via ctypes if exposed
try:
    import ctypes
    addr = d.contact[0]._bytestructure if hasattr(d.contact[0], '_bytestructure') else None
    print("bytestructure available:", addr is not None)
except Exception as e:
    print("ctypes check failed:", e)
