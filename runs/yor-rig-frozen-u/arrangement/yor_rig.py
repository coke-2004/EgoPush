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


def mount_cameras(base, native_height, chassis_y, raised_brackets=False):
    # base is pitched in the upstream CAD; these specifications are in level chassis axes.
    cad = Rotation.from_euler("y", -np.pi/2)
    for index, name in enumerate(CAMERAS):
        yaw = index*np.pi/2
        outward = np.array([np.cos(yaw), np.sin(yaw), 0.])
        right = np.array([np.sin(yaw), -np.cos(yaw), 0.])
        up = np.array([0., 0., 1.])
        pitch = np.deg2rad(20)
        optical_height = .73 if raised_brackets else .51
        optical = outward*.115 + [0., chassis_y, optical_height-native_height]
        if raised_brackets:
            # Slender outboard risers leave the moving central telescope clear.
            foot = outward*.095 + [0.,chassis_y,.50-native_height]
            mount = ET.SubElement(base, "body", name=name+"_riser", pos=xmlvec(cad.apply(foot)))
            start = cad.apply(-.055*outward)
            top = cad.apply(np.array([0.,0.,.22]))
            for a,b,mass in [(start,np.zeros(3),.022),(np.zeros(3),top,.045)]:
                ET.SubElement(mount,"geom",type="capsule",fromto=xmlvec(np.r_[a,b]),
                              size=".005",mass=str(mass),rgba=".24 .25 .25 1",contype="2",conaffinity="3")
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


def visible_side_centers(world, camera):
    """Estimate a 26 cm cube's center from a complete vertical face on a low camera."""
    from scipy.ndimage import label, find_objects
    from .perception import projection
    rgb, depth = world.observation(camera)
    t, rotation = world.geometry(camera)
    fx, fy, cx, cy = projection(world, camera, *depth.shape)
    red, green, blue = rgb.astype(np.float32).transpose(2, 0, 1)
    orange = (red > 1.55*green) & (green > 1.25*blue) & np.isfinite(depth)
    v, u = np.nonzero(orange[:-1,:-1] & orange[1:,:-1] & orange[:-1,1:])
    def lift(v, u):
        z = depth[v,u]
        return np.column_stack(((u+.5-cx)*z/fx, (cy-v-.5)*z/fy, -z)) @ rotation.T + t
    points = lift(v,u)
    normals = np.cross(lift(v+1,u)-points, lift(v,u+1)-points)
    normals /= np.maximum(np.linalg.norm(normals, axis=1)[:,None], 1.e-12)
    normals *= np.where(np.sum(normals*(t-points),axis=1)>0, 1., -1.)[:,None]
    valid = (np.abs(normals[:,2])<.2) & (points[:,2]>.02) & (points[:,2]<.245)
    image = np.full(depth.shape,-1,dtype=int)
    image[v[valid],u[valid]] = np.flatnonzero(valid)
    groups, _ = label(image>=0)
    result = []
    for idx, region in enumerate(find_objects(groups),1):
        if region is None:continue
        sel = image[region][groups[region]==idx]
        if len(sel)<20:continue
        # Allow two adjacent faces in a connected component. Test each dominant direction.
        angles = np.arctan2(normals[sel,1],normals[sel,0])
        counts, edges = np.histogram(angles,bins=36,range=(-np.pi,np.pi))
        for peak in np.argsort(counts)[::-1][:3]:
            if not counts[peak]:continue
            a = (edges[peak]+edges[peak+1])/2
            face = sel[np.cos(angles-a)>np.cos(np.deg2rad(13))]
            normal = normals[face,:2].mean(axis=0)
            normal /= max(np.linalg.norm(normal),1.e-9)
            tangent = np.array([-normal[1],normal[0]])
            xyz = points[face]
            across = xyz[:,:2] @ tangent
            along = xyz[:,:2] @ normal
            width = np.ptp(across)
            if not (.205 < width < .28 and np.ptp(xyz[:,2])>.09 and np.ptp(along)<.022):
                continue
            center = tangent*(across.max()+across.min())*.5 + normal*(np.median(along)-.13)
            if all(np.linalg.norm(center-q)>.16 for q in result):result.append(center)
    return result


class YORFaceRig(YORJointRecovery):
    def visible(self, cam, raised=False):
        found = super().visible(cam, raised)
        if raised or cam not in CAMERAS:return found
        for center in visible_side_centers(self,cam):
            if all(np.linalg.norm(center-p)>.18 for p in found):found.append(center)
        return found


class RememberedViewController(JointRecoveryController):
    def inspect_missing_neighbors(self):
        # With an obstructed fixed camera, a stationary neighbor often remains
        # visible at the head bearing which succeeded on the preceding tick.
        from .yor import SWEEP
        previous = self.all_cameras
        saved = self.eye.d.ctrl[self.eye.head].copy()
        self.stop()
        try:
            cached = getattr(self, "neighbor_view", None)
            if cached is not None:
                self.all_cameras = (*CAMERAS, cached)
                try:
                    Controller.see(self, True)
                    return
                except RuntimeError as exc:
                    if "lost box neighborhood" not in str(exc):
                        raise
            self.all_cameras = (*CAMERAS, *SWEEP)
            Controller.see(self, True)
            self.neighbor_view = self.best_camera if self.best_camera in SWEEP else None
        finally:
            self.all_cameras = previous
            if self.preferred not in CAMERAS:
                self.preferred = CAMERAS[0]
            self.eye.look(*saved)


class YORRememberedView(YORFaceRig):
    controller_type = RememberedViewController


class StockSearchController(RememberedViewController):
    """Revisit viewpoints around stored objects when all planned pickups fail."""
    def approach_transfer(self, pairs, index, stock):
        from .controller import rot
        try:
            return super().approach_transfer(pairs,index,stock)
        except RuntimeError as exc:
            if not ("stock box not visible" in str(exc) or "no clear approach" in str(exc)):
                raise
            reason = str(exc)
        source, slot = pairs[index]
        # Look outward from the stored stock neighborhood and the opposite
        # boundary of the assembly, using only previously seen boxes.
        nodes = np.array(list(self.nodes.values()))
        current = self.nodes[self.reference] - rot(-self.angle) @ self.last
        directions = np.array([[1.,0.],[0.,1.],[-1.,0.],[0.,-1.]])
        views = [nodes[np.argmax(nodes @ v)] + .95*v for v in directions]
        views.sort(key=lambda p: np.linalg.norm(p-current))
        for stand in [None,*views]:
            if stand is not None:
                try:
                    self.navigate(stand+rot(-self.angle)@self.tip, "inspect stock perimeter", tol=.14)
                except RuntimeError as exc:
                    if "no clear approach" in str(exc) or "timeout" in str(exc):continue
                    raise
            # Compare all detected objects against accepted deposits. Require
            # agreement of independent nearby anchors before treating a new
            # orange cube as a candidate. The remaining stock is interchangeable.
            self.rescan_route()
            anchors = [i for i in self.measured if i >= self.count]
            if len(anchors)<3:continue
            offsets = np.array([self.measured[i]-rot(self.angle)@self.nodes[i] for i in anchors])
            shift = np.median(offsets,axis=0)
            if np.max(np.linalg.norm(offsets-shift,axis=1))>.10:
                if not getattr(self.eye, "robust_search_alignment", False):
                    continue
                # A disturbed or misidentified deposit can disagree with an
                # otherwise consistent group. Require a strict, spread-out majority.
                inliers = np.linalg.norm(offsets-shift, axis=1) <= .08
                positions = np.array([self.measured[i] for i in anchors])[inliers]
                if len(positions) < 3 or 2*len(positions) <= len(anchors):
                    continue
                if np.max(np.linalg.norm(positions[:,None]-positions, axis=2)) < .8:
                    continue
                shift = np.median(offsets[inliers], axis=0)
                print("stock search using agreeing deposits", len(positions), len(anchors), flush=True)
            fixed = np.array([point for i,point in self.nodes.items() if i not in stock])
            observations = self.scan(self.all_cameras)
            loose = [rot(-self.angle)@(point-shift) for point in observations
                     if np.min(np.linalg.norm(fixed-(rot(-self.angle)@(point-shift)),axis=1))>.46]
            if getattr(self.eye, "exclude_observed_deposits", False):
                visible_deposits = np.array([self.measured[i] for i in anchors])
                before = len(loose)
                loose = [q for q in loose if np.min(np.linalg.norm(
                    visible_deposits - (rot(self.angle) @ q + shift), axis=1)) > .34]
                if len(loose) < before:
                    print("excluded observed deposit from loose detections", before-len(loose), flush=True)
            if not loose:continue
            point = min(loose,key=lambda q:np.linalg.norm(self.relative(q)-self.tip))
            future = min(range(index,len(pairs)),key=lambda k:np.linalg.norm(self.nodes[pairs[k][0]]-point))
            candidate, later_slot = pairs[future]
            if candidate == self.reference:continue
            original = self.nodes[candidate].copy()
            self.nodes[candidate] = point
            try:
                self.go(point,"approach stock box",candidate,tol=.17)
            except RuntimeError as exc:
                self.nodes[candidate] = original
                if "stock box not visible" in str(exc) or "no clear approach" in str(exc):continue
                raise
            pairs[index],pairs[future] = (candidate,slot),(source,later_slot)
            print("reacquired loose stock from assembly neighborhood", candidate, flush=True)
            return candidate
        raise RuntimeError(reason)


class YORStockSearch(YORRememberedView):
    controller_type = StockSearchController


class YORBracketRig(YORStockSearch):
    add_survey = "bracket_rgbd"


class YORClearanceRig(YORBracketRig):
    # Largest low chassis rail extent plus half the cube diagonal. The
    # route search can subtract 15 mm in its final, tight-clearance mode.
    neighbor_clearance = (.46,.46)
    transit_clearance = neighbor_clearance


class AlternateDeliveryController(StockSearchController):
    def navigate(self, target, stage, *args, **kwargs):
        from .controller import rot
        from .route import route
        try:
            return super().navigate(target,stage,*args,**kwargs)
        except RuntimeError as exc:
            if stage != "place relative to neighbor" or "no clear approach" not in str(exc):
                raise
            reason=str(exc)
        self.stop()
        self.see(True)
        obs=np.array([self.relative(node) for node in self.nodes.values()])
        slot=self.relative(target)
        
        for turn in (np.pi/2,-np.pi/2):
            # Fixed base center, rotating hands: check the swept path of the
            # lifted cube and allow enough room for the rotating chassis corners.
            if np.min(np.linalg.norm(obs,axis=1)) < .54:continue
            swept=np.array([rot(-a)@self.tip for a in np.linspace(0,turn,25)])
            if np.min(np.linalg.norm(obs[None,:,:]-swept[:,None,:],axis=2)) < .39:continue
            mat=rot(turn)
            protected = self.deposited_clearance() if hasattr(self, "deposited_clearance") else self.eye.neighbor_clearance
            footprint = [protected if i >= self.count else self.eye.route_clearance for i in self.nodes]
            try:
                route(mat@slot-self.tip,obs@mat.T,True,self.tip,footprint,
                      self.eye.landmark_radius,verify_segments=True)
            except RuntimeError:continue
            heading=self.angle+turn
            for tick in range(100):
                self.see(tick%4==0)
                error=heading-self.angle
                if abs(error)<np.deg2rad(2.5):break
                self.eye.turn(float(np.clip(-error,-.22,.22)))
                self.drive(np.zeros(2),.3)
            self.eye.turn(0);self.stop()
            if abs(heading-self.angle)>np.deg2rad(4):break
            self.transit_heading=heading
            print("alternate observed delivery heading",round(heading,2),flush=True)
            return super().navigate(target,stage,*args,**kwargs)
        raise RuntimeError(reason)


class YORAlternateDelivery(YORClearanceRig):
    controller_type=AlternateDeliveryController
    protect_completed_only=True
    transit_clearance=YORBracketRig.transit_clearance


class ProjectedClearanceController(AlternateDeliveryController):
    def deposited_clearance(self):
        """Project the accepted square's orientation into the current chassis axes."""
        angle = self.angle - getattr(self, "plan_angle", self.angle)
        folded = abs((angle + np.pi / 4) % (np.pi / 2) - np.pi / 4)
        # Include the largest yaw error permitted by this controller.
        conservative = min(np.pi / 4, folded + np.deg2rad(getattr(self.eye, "accepted_yaw_limit", 3.8)))
        box_extent = .13 * (np.cos(conservative) + np.sin(conservative))
        return np.array([.258, .261]) + box_extent + .015


class YORProjectedClearance(YORAlternateDelivery):
    controller_type = ProjectedClearanceController


class AssemblyYawController(ProjectedClearanceController):
    """Use the observed scatter of released edges when deciding to grasp again."""

    def accept_release_angle(self, degrees):
        previous = getattr(self, "accepted_yaw_squared", 0.)
        total = previous + degrees ** 2
        if abs(degrees) > self.eye.accepted_yaw_limit or total > (self.placed + 1) * 4.0 ** 2:
            return False
        self.accepted_yaw_squared = total
        return True


class YORAssemblyYaw(YORProjectedClearance):
    controller_type = AssemblyYawController
    accepted_yaw_limit = 6.0


class TrackedCorrectionController(AssemblyYawController):
    """Recognize the released cube relative to stationary neighbors during regrasp."""

    correction_node = None

    def correct_released_box(self, center):
        from .controller import rot
        self.correction_node = self.slot + rot(-self.angle) @ (center - self.relative(self.slot))
        try:
            super().correct_released_box(center)
        finally:
            self.correction_node = None

    def correction_fit(self):
        from .boxfit import grounded_lid, local_box
        self.see(True)
        expected = self.relative(self.correction_node)
        neighbors = list(self.measured.values())
        for cameras in (self.eye.fit_cameras, ("rig_front",)):
            fit = local_box(self.eye, expected, neighbors=neighbors, cameras=cameras)
            if fit is None:
                fit = grounded_lid(self.eye, expected, cameras=cameras)
            if fit is None or np.linalg.norm(fit[:2] - expected) > .16:
                continue
            if all(np.linalg.norm(fit[:2] - p) > .20 for p in neighbors):
                return fit
        return None

    def grip_zone(self, radius):
        if self.correction_node is None:
            return super().grip_zone(radius)
        fit = self.correction_fit()
        if fit is not None and np.linalg.norm(fit[:2] - self.tip) < radius:
            return fit[:2]
        return None

    def ground(self):
        from .controller import wrap
        if self.correction_node is None:
            return super().ground()
        fit = self.correction_fit()
        if fit is None:
            return Controller.ground(self)
        return fit[:2], wrap(fit[-1])


class YORTrackedCorrection(YORAssemblyYaw):
    controller_type = TrackedCorrectionController


class ObservedBrakingController(TrackedCorrectionController):
    """Limit the velocity toward a nearby deposited cube before the next observation."""

    def observed_route_obstacles(self, predictions):
        return [self.measured.get(i, prediction) if i >= self.count else prediction
                for i, prediction in zip(self.nodes, predictions)]

    def brake_for_deposits(self, command, interval):
        deposits = [i for i in self.nodes if i >= self.count]
        if not deposits:
            return command
        extent = self.deposited_clearance()
        speed = np.linalg.norm(command)
        limited = command * min(1., .22 / max(speed, .001))
        for i in deposits:
            point = self.measured[i] if i in self.measured else self.relative(self.nodes[i])
            clearance = np.abs(point) - extent
            axis = np.argmax(clearance)
            # This separating axis can keep the two footprints disjoint while
            # retaining the tangential component needed to pass the cube.
            remaining = max(0., clearance[axis])
            decel = (.40, .55)[axis]
            # v*interval + v^2/(2*a) <= distance to contact.
            allowed = np.sqrt((decel * interval)**2 + 2 * decel * remaining) - decel * interval
            toward = limited[axis] * np.sign(point[axis])
            if toward > allowed:
                limited[axis] = np.sign(point[axis]) * allowed
        return limited


class YORObservedBraking(YORTrackedCorrection):
    controller_type = ObservedBrakingController


class SurfaceBrakingController(TrackedCorrectionController):
    """Keep the chassis clear of visible cube surfaces during unloaded travel."""

    def brake_for_deposits(self, command, interval):
        from .perception import projection
        if self.carrying or not self.placed:
            return command
        limited = command * min(1., .22 / max(np.linalg.norm(command), .001))
        extent = np.array([.258, .261]) + .025
        for cam in CAMERAS:
            rgb, depth = self.eye.observation(cam)
            red, green, blue = rgb[::4, ::4].astype(float).transpose(2, 0, 1)
            y, x = np.nonzero((red > 1.55 * green) & (green > 1.25 * blue) &
                              (depth[::4, ::4] < 1.2))
            if not len(y):
                continue
            y, x = 4 * y, 4 * x
            z = depth[y, x]
            fx, fy, cx, cy = projection(self.eye, cam, *depth.shape)
            origin, axes = self.eye.geometry(cam)
            points = np.column_stack(((x+.5-cx)*z/fx, (cy-y-.5)*z/fy, -z)) @ axes.T + origin
            xy = points[(points[:, 2] > .015) & (points[:, 2] < .29), :2]
            clearance = np.abs(xy) - extent
            separating = np.argmax(clearance, axis=1)
            for axis, decel in enumerate((.40, .55)):
                toward = (separating == axis) & (xy[:, axis] * limited[axis] > 0)
                if np.count_nonzero(toward) < 3:
                    continue
                remaining = max(0., np.partition(clearance[toward, axis], 2)[2])
                allowed = np.sqrt((decel * interval)**2 + 2 * decel * remaining) - decel * interval
                limited[axis] = np.clip(limited[axis], -allowed, allowed)
        return limited


class YORSurfaceBraking(YORTrackedCorrection):
    controller_type = SurfaceBrakingController


class PickupSweepController(TrackedCorrectionController):
    """Check the chassis sweep required to square the hands to a stock cube."""

    def go(self, target, stage, *args, **kwargs):
        from .controller import rot, wrap
        from .yor_control import PickupUnavailable
        result = super().go(target, stage, *args, **kwargs)
        if stage != "approach stock box" or not self.placed:
            return result
        fit = self.fit_ground_box(self.focus)
        if fit is None:
            return result
        center, angle = fit[:2], wrap(fit[-1])
        observed = self.scan(CAMERAS)
        neighbors = observed[np.linalg.norm(observed - center, axis=1) > .24]
        if not len(neighbors):
            return result
        for turn, standoff in self.pickup_options(angle):
            if self.sweep_clear(center, turn, standoff, neighbors):
                self.pickup_alignment = (turn, standoff)
                return result
        raise PickupUnavailable("no clear approach through observed pickup rotation")

    def pickup_options(self, angle):
        return [(angle, .17)]

    def sweep_clear(self, center, angle, standoff, neighbors):
        from .controller import rot
        turning_stance = self.tip + [standoff, 0.] if abs(angle) > np.deg2rad(3) else center
        # The base pivots about the cube while moving the hand to its standoff,
        # then advances straight to center the cube between the open fingers.
        extent = np.array([.258, .261]) + .13 * np.sqrt(2) + .015
        previous = np.maximum(0., np.min(extent - np.abs(neighbors), axis=1))
        for start, end, begin, finish in ((center, turning_stance, 0., angle),
                                           (turning_stance, self.tip - [.025, 0.], angle, angle)):
            for f in np.linspace(0., 1., 18)[1:]:
                relative = (neighbors-center) @ rot(-(begin + f*(finish-begin))).T + start + f*(end-start)
                penetration = np.maximum(0., np.min(extent - np.abs(relative), axis=1))
                if np.any(penetration > previous + .001):
                    return False
                previous = penetration
        return True


class YORPickupSweep(YORTrackedCorrection):
    controller_type = PickupSweepController


class SquareFaceApproachController(PickupSweepController):
    def pickup_options(self, angle):
        # A cube offers another pair of parallel faces one quarter-turn away.
        # First retain the nominal face and shorten the lever arm when needed.
        alternate = angle - np.copysign(np.pi / 2, angle)
        return [(turn, gap) for turn in (angle, alternate) for gap in (.17, .085, .025)]


class YORSquareFaceApproach(YORTrackedCorrection):
    controller_type = SquareFaceApproachController


class ReachableSlotController(SquareFaceApproachController):
    """Reorder unfinished slots when a loaded leg becomes inaccessible."""

    def deliver(self, pairs, index):
        try:
            return super().deliver(pairs, index)
        except RuntimeError as exc:
            if "no clear approach" not in str(exc):
                raise
            reason = str(exc)
        self.stop()
        self.see(True)
        pending = np.array([self.relative(slot) for _, slot in pairs[index:]])
        obstacles = np.array([self.relative(point) for point in self.nodes.values()])
        distances = np.linalg.norm(pending - self.tip, axis=1)
        for j in np.argsort(distances):
            if j == 0:
                continue
            candidate = pending[j]
            if np.min(np.linalg.norm(obstacles - candidate, axis=1)) < .38:
                continue
            # Keep the nominal base stances for every other unfinished slot open.
            from .controller import rot
            nominal_tip = rot(self.angle - self.plan_angle) @ self.tip
            gaps = np.abs((np.delete(pending, j, axis=0) - nominal_tip - candidate)
                          @ rot(self.angle - self.plan_angle))
            if np.any(np.all(gaps < self.eye.route_clearance, axis=1)):
                continue
            later = index + int(j)
            source, original_slot = pairs[index]
            later_source, new_slot = pairs[later]
            pairs[index], pairs[later] = (source, new_slot), (later_source, original_slot)
            try:
                return super().deliver(pairs, index)
            except RuntimeError as exc:
                if "no clear approach" not in str(exc):
                    raise
                pairs[index], pairs[later] = (source, original_slot), (later_source, new_slot)
        raise RuntimeError(reason)


class YORReachableSlot(YORSquareFaceApproach):
    controller_type = ReachableSlotController


class StockObservationController(SquareFaceApproachController):
    """Reconcile unclaimed visual detections with stock that moved between visits."""

    def see(self, full=False):
        result = super().see(full)
        if full and not self.discovery and self.placed and self.measured:
            self.observe_loose_stock()
        return result

    def observe_loose_stock(self):
        from .controller import rot
        anchors = [i for i in self.measured if i >= self.count]
        if len(anchors) < 3:
            return
        rotation = rot(self.angle)
        offsets = np.array([self.measured[i] - rotation @ self.nodes[i] for i in anchors])
        shift = np.median(offsets, axis=0)
        if np.max(np.linalg.norm(offsets - shift, axis=1)) > .08:
            return
        stock = [i for i in self.nodes if 0 <= i < self.count and i not in self.measured]
        if not stock:
            return
        votes = self.__dict__.setdefault("stock_sightings", {})
        known = np.array(list(self.nodes.values()))
        for point in self.scan(CAMERAS):
            if np.linalg.norm(point - self.tip) < .45:
                continue
            local = rotation.T @ (point - shift)
            if np.min(np.linalg.norm(known - local, axis=1)) < .32:
                continue
            distances = np.array([np.linalg.norm(self.nodes[i] - local) for i in stock])
            candidates = np.flatnonzero(distances < .85)
            if len(candidates) != 1:
                continue
            key = stock[candidates[0]]
            previous = votes.get(key)
            if previous is None or np.linalg.norm(previous[0] - local) > .08:
                votes[key] = (local, point.copy(), False)
            elif np.linalg.norm(previous[1] - point) > .25:
                votes[key] = ((previous[0] + local) / 2, previous[1], True)

    def approach_transfer(self, pairs, index, stock):
        for key, (center, _, confirmed) in list(getattr(self, "stock_sightings", {}).items()):
            if confirmed and key in stock and key not in self.measured and key != self.reference:
                self.nodes[key] = center
                del self.stock_sightings[key]
                print("updated loose stock from independent box neighborhoods", key, flush=True)
        return super().approach_transfer(pairs, index, stock)


class YORStockObservation(YORSquareFaceApproach):
    controller_type = StockObservationController


class DepositRecognitionController(ReachableSlotController):
    """Recognize an accepted cube by its displacement from independent landmarks."""

    def neighbor_signature(self, center):
        from .controller import rot
        rotation = rot(-self.angle)
        return {i: rotation @ (p-center) for i, p in self.measured.items()
                if .35 < np.linalg.norm(p-center) < 3.4}

    def remember_deposit_neighbors(self, center):
        if not hasattr(self, "deposit_signatures"):
            self.deposit_signatures = []
        self.deposit_signatures.append(self.neighbor_signature(center))

    def go(self, target, stage, *args, **kwargs):
        from .yor_control import PickupUnavailable
        result = super().go(target, stage, *args, **kwargs)
        if stage != "approach stock box" or not self.placed or self.carrying:
            return result
        self.see(True)
        fit = self.fit_ground_box(self.focus)
        if fit is None:
            return result
        now = self.neighbor_signature(fit[:2])
        for old in reversed(self.deposit_signatures):
            consistent = [old[i] for i in old.keys() & now.keys()
                          if np.linalg.norm(now[i] - old[i]) < .10]
            if any(np.linalg.norm(a-b) > .8 for j,a in enumerate(consistent) for b in consistent[:j]):
                print("pickup matches accepted deposit neighborhood", flush=True)
                raise PickupUnavailable("stock box not visible: candidate matches accepted deposit")
        return result


class YORRecognizedStock(YORReachableSlot):
    controller_type = DepositRecognitionController


class YORConsensusStock(YORReachableSlot):
    robust_search_alignment = True


class ObservedDepositGuard(ReachableSlotController):
    def go(self, target, stage, *args, **kwargs):
        from .yor_control import PickupUnavailable
        result = super().go(target, stage, *args, **kwargs)
        if stage == "approach stock box" and self.placed and not self.carrying:
            fit = self.fit_ground_box(self.focus)
            if fit is not None and any(np.linalg.norm(p-fit[:2]) < .16
                                       for i,p in self.measured.items() if i >= self.count):
                print("pickup stance overlaps observed deposit", flush=True)
                raise PickupUnavailable("stock box not visible: fitted face belongs to observed deposit")
        return result


class YORObservedDepositGuard(YORConsensusStock):
    controller_type = ObservedDepositGuard
    exclude_observed_deposits = True
