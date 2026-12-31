"""Fixed four-direction RGB-D rig for YOR's stationary lower mast."""
from xml.etree import ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .scene import xmlvec
from .yor import YORVerifiedPickupTransit
from .yor_control import YORStockRefreshController
from .controller import Controller

DIRECTIONS = ("front", "left", "back", "right")
CAMERAS = tuple("rig_" + direction for direction in DIRECTIONS)


def mount_cameras(base, native_height, chassis_y):
    # base is pitched in the upstream CAD; these specifications are in level chassis axes.
    cad = Rotation.from_euler("y", -np.pi/2)
    for index, name in enumerate(CAMERAS):
        yaw = index*np.pi/2
        outward = np.array([np.cos(yaw), np.sin(yaw), 0.])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
        up = np.array([0., 0., 1.])
        pitch = np.deg2rad(20)
        optical = outward*.115 + [0., chassis_y, .51-native_height]
        axes = np.r_[cad.apply(right), cad.apply(outward*np.sin(pitch)+up*np.cos(pitch))]
        housing = ET.SubElement(base, "body", name=name+"_housing",
                                pos=xmlvec(cad.apply(optical)), xyaxes=xmlvec(axes))
        # Camera looks down local -Z, with the enclosure behind its optical window.
        ET.SubElement(housing, "geom", type="box", pos="0 0 .013", size=".039 .014 .012",
                      mass=".075", rgba=".12 .14 .15 1", contype="2", conaffinity="3")
        ET.SubElement(housing, "camera", name=name, fovy="70")


class FixedRigController(YORStockRefreshController):
    def see(self, full=False):
        # The panorama is four co-timed local images. Reading it does not turn the head.
        return Controller.see(self, full)


class YORFixedRig(YORVerifiedPickupTransit):
    add_survey = "fixed_rgbd"
    controller_type = FixedRigController
    discovery_cameras = all_cameras = CAMERAS
    aliases = {**YORVerifiedPickupTransit.aliases, **{cam:cam for cam in CAMERAS}}
    replay_cameras = tuple(zip(CAMERAS, ("固定前","固定左","固定后","固定右"))) + YORVerifiedPickupTransit.replay_cameras
    travel_pitch = 1.1


class JointRecoveryController(FixedRigController):
    def inspect_missing_neighbors(self):
        """Hold the base and borrow the movable stock head on correspondence loss."""
        from .yor import SWEEP
        self.stop()
        previous = self.all_cameras
        self.all_cameras = (*CAMERAS, *SWEEP)
        try:
            saved = self.eye.d.ctrl[self.eye.head].copy()
            try:
                Controller.see(self, True)
            finally:
                self.eye.look(*saved)
        finally:
            self.all_cameras = previous
        if self.preferred not in CAMERAS:
            self.preferred = CAMERAS[0]
        print("reacquired neighborhood with head and fixed rig", flush=True)


class YORJointRecovery(YORFixedRig):
    controller_type = JointRecoveryController
