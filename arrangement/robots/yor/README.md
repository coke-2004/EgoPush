# Sophia / YOR

The MJCF and the referenced meshes are taken from [Sophia-Sim-Assets, commit 31c009e](https://github.com/adityx23/Sophia-Sim-Assets/tree/31c009e4e6b120460bf7d01ec70dc219c8585db5). Upstream describes this as the Sophia configuration of the YOR mobile manipulator. See the accompanying upstream LICENSE.

The adapter assembles the scatter scene at load time. All four independently steered wheels, both seven-axis arms, the lift, finger collision meshes, calibrated stereo head and wrist camera mounts come from that model. MuJoCo supplies synthetic metric depth at the optical mounts. Stock wrist RGB hardware does not by itself supply those depth measurements on a real robot.

The local grasp.npz contains two arrays of joint targets, open and clamp, ordered left/right and joints 1–7. The controller squeezes opposite cube faces with the two arms and uses the lift to raise/lower the payload. No cube joints or constraints are introduced to hold a payload.
