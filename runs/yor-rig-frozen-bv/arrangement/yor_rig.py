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
            if np.max(np.linalg.norm(offsets-shift,axis=1))>.10:continue
            fixed = np.array([point for i,point in self.nodes.items() if i not in stock])
            observations = self.scan(self.all_cameras)
            loose = [rot(-self.angle)@(point-shift) for point in observations
                     if np.min(np.linalg.norm(fixed-(rot(-self.angle)@(point-shift)),axis=1))>.46]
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
        turns = getattr(self.eye, "loaded_turns", (np.pi/2, -np.pi/2))
        if self.turn_for_delivery(target, turns):
            try:
                return super().navigate(target,stage,*args,**kwargs)
            except RuntimeError as exc:
                if "no clear approach" not in str(exc) or not getattr(self.eye, "fine_delivery_turns", ()):
                    raise
                reason = str(exc)
        fine_turns = getattr(self.eye, "fine_delivery_turns", ())
        if fine_turns and self.turn_for_delivery(target, fine_turns):
            print("reobserved loaded route from fine heading", flush=True)
            return super().navigate(target,stage,*args,**kwargs)
        raise RuntimeError(reason)

    def turn_for_delivery(self, target, turns):
        from .controller import rot
        from .route import route
        self.stop()
        self.see(True)
        obs=np.array([self.relative(node) for node in self.nodes.values()])
        slot=self.relative(target)
        
        for turn in turns:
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
            return True
        return False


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

    def brake_for_deposits(self, command, interval, *, pickup_pivot=False):
        from .perception import projection
        floor_only = getattr(self.eye, "floor_surface_braking", False)
        if (self.carrying and not floor_only) or not self.placed:
            return command
        limited = command.copy() if floor_only else command * min(1., .22 / max(np.linalg.norm(command), .001))
        extent = np.array([.258, .261]) + .025
        for cam in getattr(self.eye, "clearance_cameras", CAMERAS):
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
            loaded_side_view = (self.carrying and getattr(self.eye, "loaded_side_lids", False)
                                and cam in LOW_SIDE_VIEWS)
            rear_stock_view = (getattr(self.eye, "rear_stock_lids", False)
                               and not self.carrying and not pickup_pivot and cam == "clearance_back")
            max_height = .29 if pickup_pivot or not floor_only or loaded_side_view or rear_stock_view else .20
            surface_points = points[(points[:, 2] > .015) & (points[:, 2] < max_height)]
            xy = surface_points[:, :2]
            clearance = np.abs(xy) - extent
            if floor_only:
                # Only surfaces intersecting the projected chassis sweep can
                # constrain this translation. Preserve commands past clear boxes.
                horizon = interval + max(abs(limited)) / .40
                end = limited * horizon
                in_sweep = np.all((xy >= np.minimum(0., end)-extent) &
                                  (xy <= np.maximum(0., end)+extent),axis=1)
                xy,clearance = xy[in_sweep],clearance[in_sweep]
                surface_points = surface_points[in_sweep]
            separating = np.argmax(clearance, axis=1)
            for axis, decel in enumerate((.40, .55)):
                toward = (separating == axis) & (xy[:, axis] * limited[axis] > 0)
                if np.count_nonzero(toward) < 3:
                    continue
                remaining = max(0., np.partition(clearance[toward, axis], 2)[2])
                allowed = np.sqrt((decel * interval)**2 + 2 * decel * remaining) - decel * interval
                if rear_stock_view and allowed < abs(limited[axis])-.001:
                    lower = clearance[toward & (surface_points[:, 2] < .20), axis]
                    if (len(lower) < 3 or np.partition(lower, 2)[2] > remaining + .001):
                        if not getattr(self, "rear_stock_brake_logged", False):
                            print("rear stock lid limited unloaded navigation", flush=True)
                            self.rear_stock_brake_logged = True
                if loaded_side_view and allowed < abs(limited[axis])-.001 and np.all(surface_points[toward,2] >= .20):
                    if not getattr(self, "loaded_lid_brake_logged", False):
                        print("loaded side lid limited navigation", flush=True)
                        self.loaded_lid_brake_logged = True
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


class YORLoadedHeadings(YORSquareFaceApproach):
    # Retain the tested quarter-turns, then inspect other base and load
    # orientations with the same swept-volume and segment clearance checks.
    loaded_turns = tuple(np.deg2rad([90, -90, 45, -45, 135, -135, 180, -180]))


class DepositPickupCheck(SquareFaceApproachController):
    """Test the fitted pickup against accepted slots using other visible anchors."""

    def go(self, target, stage, *args, **kwargs):
        from .controller import rot
        from .yor_control import PickupUnavailable
        result = super().go(target, stage, *args, **kwargs)
        if stage != "approach stock box" or not self.placed or self.carrying:
            return result
        fit = self.fit_ground_box(self.focus)
        if fit is None:
            return result
        center = fit[:2]
        anchors = [(i, p) for i, p in self.measured.items()
                   if np.linalg.norm(p-center) > .55 and (not args or i != args[0])]
        if len(anchors) < 3:
            return result
        rotation = rot(self.angle)
        shifts = np.array([p - rotation @ self.nodes[i] for i, p in anchors])
        consistent = np.linalg.norm(shifts-np.median(shifts,axis=0),axis=1) <= .08
        points = np.array([p for _, p in anchors])[consistent]
        if len(points) < 3 or 2*len(points) <= len(anchors):
            return result
        if np.max(np.linalg.norm(points[:, None]-points,axis=2)) < .8:
            return result
        shift = np.median(shifts[consistent],axis=0)
        deposits = [rotation @ q + shift for i,q in self.nodes.items() if i >= self.count]
        if deposits and min(np.linalg.norm(d-center) for d in deposits) < .22:
            print("pickup rejected at independently observed deposit position",flush=True)
            raise PickupUnavailable("stock box not visible: fitted cube at accepted slot")
        return result


class YORDepositPickupCheck(YORLoadedHeadings):
    controller_type = DepositPickupCheck


class NeighborLockedGrasp(DepositPickupCheck):
    locked_source = None

    def go(self, target, stage, *args, **kwargs):
        result = super().go(target, stage, *args, **kwargs)
        if stage == "approach stock box" and args and self.placed:
            origin = self.nodes[args[0]]
            if any(np.linalg.norm(point-origin) < .62 for i,point in self.nodes.items() if i != args[0]):
                self.locked_source = args[0]
        return result

    def secure(self):
        try:
            return super().secure()
        finally:
            self.locked_source = None

    def locked_fit(self):
        from .controller import rot
        from .boxfit import grounded_lid, local_box
        self.see(True)
        source = self.nodes[self.locked_source]
        basis = rot(self.angle)
        offsets = [p-basis@self.nodes[i] for i,p in self.measured.items()
                   if np.linalg.norm(self.nodes[i]-source) > .65]
        if len(offsets) < 3:
            return None
        offsets = np.asarray(offsets)
        good = np.linalg.norm(offsets-np.median(offsets,axis=0),axis=1) < .09
        if good.sum() < 3 or good.sum()*2 <= len(offsets):
            return None
        shift = np.median(offsets[good],axis=0)
        center = basis@source + shift
        neighbors = [basis@p+shift for i,p in self.nodes.items() if i != self.locked_source]
        fit = grounded_lid(self.eye,center)
        if fit is None or np.linalg.norm(fit[:2]-center) > .13:
            fit = local_box(self.eye,center,neighbors=neighbors)
        if fit is not None and np.linalg.norm(fit[:2]-center) <= .13:
            return fit
        if (getattr(self.eye, "verify_displaced_stock", False)
                and fit is not None and self.locked_source != self.reference
                and good.sum() >= 4 and good.sum() >= .75 * len(offsets)):
            return self.verify_displaced_stock(center, neighbors, fit, basis, shift)
        return None

    def verify_displaced_stock(self, center, neighbors, coarse, basis, shift):
        from .boxfit import grounded_lid
        from .controller import wrap
        lids = []
        for cam in ("ego", "close", "rig_front"):
            lid = grounded_lid(self.eye, center, cameras=(cam,))
            if (lid is None and cam == "rig_front"
                    and getattr(self.eye, "verify_stereo_faces", False)):
                for view, top in zip(("ego", "close"), lids):
                    faces = visible_side_centers(self.eye, view)
                    matches = [face for face in faces if np.linalg.norm(face-top[:2]) < .025]
                    if len(matches) != 1:
                        return None
                break
            if lid is None or np.linalg.norm(lid[:2] - coarse[:2]) > .025:
                return None
            lids.append(lid)
        centers = np.array([lid[:2] for lid in lids])
        if np.linalg.norm(centers[:,None] - centers, axis=2).max() > .025:
            return None
        if any(abs(wrap(lid[-1] - lids[0][-1])) > np.deg2rad(6) for lid in lids):
            return None
        corrected = centers.mean(axis=0)
        distance = np.linalg.norm(corrected - center)
        if not .13 < distance <= .30:
            return None
        others = list(neighbors) + [p for i,p in self.measured.items() if i != self.locked_source]
        if any(np.linalg.norm(p-corrected) < max(.32, distance+.13) for p in others):
            return None
        if len(lids) == 2:
            print("confirmed displaced stock with two lids and two side faces", self.locked_source, flush=True)
        self.nodes[self.locked_source] = basis.T @ (corrected - shift)
        result = lids[0].copy()
        result[:2] = corrected
        if len(lids) == 3:
            print("updated displaced stock from three observed lids", self.locked_source, flush=True)
        return result

    def ground(self):
        from .controller import wrap
        if self.locked_source is None:
            return super().ground()
        for pitch in (None,.85,1.1):
            if pitch is not None:
                self.eye.look(0,pitch)
            fit = self.locked_fit()
            if fit is not None:
                return fit[:2],wrap(fit[-1])
        raise RuntimeError("crowded pickup target not confirmed by neighboring boxes")

    def grip_zone(self,radius):
        if self.locked_source is None:
            return super().grip_zone(radius)
        fit = self.locked_fit()
        if fit is not None and np.linalg.norm(fit[:2]-self.tip) < radius:
            return fit[:2]
        return None


class YORNeighborLockedGrasp(YORDepositPickupCheck):
    controller_type = NeighborLockedGrasp


class YORDeferredDestination(YORNeighborLockedGrasp):
    defer_occupied_slot = True


class YOROffsetGrid(YORDeferredDestination):
    retry_offset_grid = True


class FloorSurfaceNavigation(NeighborLockedGrasp):
    brake_for_deposits = SurfaceBrakingController.brake_for_deposits


class YORFloorSurfaceNavigation(YOROffsetGrid):
    controller_type = FloorSurfaceNavigation
    floor_surface_braking = True


class AssemblyReleaseFrame(FloorSurfaceNavigation):
    def remember_nominal_slot(self, node, slot):
        if not hasattr(self, "nominal_slots"):
            self.nominal_slots = {}
        self.nominal_slots[node] = slot.copy()

    def release_slot_view(self, slot):
        nominal = getattr(self, "nominal_slots", {})
        ids = [i for i in self.measured if i in nominal]
        fallback = self.relative(slot)
        if len(ids) < 4:
            return fallback
        from .controller import rot
        measured = np.array([self.measured[i] for i in ids])
        inferred = np.array([p + rot(self.angle) @ (slot-self.nodes[i])
                             for i,p in zip(ids,measured)])
        if np.max(np.linalg.norm(inferred - np.median(inferred,axis=0),axis=1)) < .10:
            return fallback
        known = np.array([nominal[i] for i in ids])
        a, b = known-known.mean(0), measured-measured.mean(0)
        if np.linalg.svd(a,compute_uv=False)[-1] < .35:
            return fallback
        u,_,v = np.linalg.svd(a.T @ b)
        rotation = u @ np.diag([1.,np.linalg.det(u @ v)]) @ v
        if np.max(np.linalg.norm(a@rotation-b,axis=1)) > .13:
            return fallback
        estimate = (slot-known.mean(0)) @ rotation + measured.mean(0)
        if np.linalg.norm(estimate-fallback) > .18:
            return fallback
        self.frame_uses = getattr(self,"frame_uses",0)+1
        if self.frame_uses == 1:
            print("release aligned to visible assembly slots", flush=True)
        return estimate


class YORAssemblyReleaseFrame(YORFloorSurfaceNavigation):
    controller_type = AssemblyReleaseFrame


class CorrectionViewAgreement(AssemblyReleaseFrame):
    def correct_released_box(self, center):
        self.last_correction_center = center.copy()
        try:
            return super().correct_released_box(center)
        finally:
            self.last_correction_center = None

    def correction_fit(self):
        from .boxfit import grounded_lid, local_box
        fit = super().correction_fit()
        if fit is not None:
            self.last_correction_center = fit[:2].copy()
            return fit
        center = self.last_correction_center
        if center is None:
            return None
        neighbors = list(self.measured.values())
        views = []
        for cameras in (self.eye.fit_cameras, ("rig_front",)):
            candidate = grounded_lid(self.eye, center, cameras=cameras)
            if candidate is None:
                candidate = local_box(self.eye, center, neighbors=neighbors, cameras=cameras)
            if candidate is None or np.linalg.norm(candidate[:2]-center) > .12:
                return None
            if any(np.linalg.norm(candidate[:2]-p) <= .20 for p in neighbors):
                return None
            views.append(candidate)
        if np.linalg.norm(views[0][:2]-views[1][:2]) > .055:
            return None
        from .controller import wrap
        if abs(wrap(views[0][-1]-views[1][-1])) > np.deg2rad(7):
            return None
        fit = views[0].copy()
        fit[:2] = (views[0][:2]+views[1][:2])*.5
        self.last_correction_center = fit[:2].copy()
        print("correction target confirmed in head and bracket views",flush=True)
        return fit


class YORCorrectionViewAgreement(YORAssemblyReleaseFrame):
    controller_type = CorrectionViewAgreement


class ShortCorrectionPivot(CorrectionViewAgreement):
    def correction_standoff(self, center, edge):
        # During regrasp the target already lies at the hands. A shorter
        # pivot keeps it in close view, provided the swept base remains clear.
        observed = np.asarray([point for cam in CAMERAS for point in self.eye.visible(cam)]).reshape(-1,2)
        neighbors = observed[np.linalg.norm(observed-center,axis=1) > .24]
        if not len(neighbors):
            return .17
        for gap in (.025, .085):
            if self.sweep_clear(center,edge,gap,neighbors):
                print("short observed correction pivot",gap,flush=True)
                return gap
        return .17


class YORShortCorrectionPivot(YORCorrectionViewAgreement):
    controller_type = ShortCorrectionPivot

class SurfaceGuardedPickup(ShortCorrectionPivot):
    def guard_pickup_pivot(self, command, rate, interval):
        limited = self.brake_for_deposits(command, interval, pickup_pivot=True)
        moving = np.abs(command) > .001
        if np.any(moving) and np.any(np.abs(limited - command) > .001):
            fraction = np.min(np.abs(limited[moving] / command[moving]))
            if not getattr(self, "pivot_guard_used", False):
                print("visible surface limited pickup pivot", flush=True)
                self.pivot_guard_used = True
            rate *= fraction
        return limited, rate


class YORSurfaceGuardedPickup(YORShortCorrectionPivot):
    controller_type = SurfaceGuardedPickup

LOW_SIDE_VIEWS = ("clearance_left", "clearance_right")


def mount_low_side_views(base, native_height, chassis_y, *, rear=False, level_rear=False):
    cad = Rotation.from_euler("y", -np.pi/2)
    pitch = np.deg2rad(32.)
    views = [(name, np.array([0., sign, 0.])) for name, sign in zip(LOW_SIDE_VIEWS, (1., -1.))]
    if rear:
        views.append(("clearance_back", np.array([-1., 0., 0.])))
    for name, outward in views:
        window = .235*outward + [0., chassis_y, .32-native_height]
        up = np.sin(pitch)*outward + [0., 0., np.cos(pitch)]
        right = np.cross(outward, [0., 0., 1.])
        vertical_drop = 0. if level_rear and name == "clearance_back" else .06
        foot = window - .065*outward - [0., 0., vertical_drop]
        bracket = ET.SubElement(base, "body", name=name+"_mount", pos=xmlvec(cad.apply(foot)))
        ET.SubElement(bracket, "geom", type="capsule", fromto=xmlvec(np.r_[np.zeros(3),cad.apply(window-foot-.020*outward)]), size=".006", mass=".038", contype="2", conaffinity="3")
        housing = ET.SubElement(base, "body", name=name+"_housing", pos=xmlvec(cad.apply(window)), xyaxes=xmlvec(np.r_[cad.apply(right),cad.apply(up)]))
        ET.SubElement(housing, "geom", type="box", pos="0 0 .013", size=".039 .014 .012", mass=".075", contype="2", conaffinity="3")
        ET.SubElement(housing, "camera", name=name, fovy="70")


class YORDualHeightRig(YORSurfaceGuardedPickup):
    add_survey = "dual_height_rgbd"
    aliases = {**YORSurfaceGuardedPickup.aliases, **{name:name for name in LOW_SIDE_VIEWS}}
    clearance_cameras = (*CAMERAS, *LOW_SIDE_VIEWS)
    replay_cameras = (*YORSurfaceGuardedPickup.replay_cameras, ("clearance_left","左侧近地"), ("clearance_right","右侧近地"))


class OppositeFaceStance(SurfaceGuardedPickup):
    def alternate_stance(self, center, angle, neighbors):
        from .controller import rot
        from .route import route
        obstacles = np.vstack([neighbors, center])
        padding = .13*np.sqrt(2) + .015
        half_base = np.array([.258, .261])
        for extra in (np.pi/2, -np.pi/2, np.pi, 0.):
            turn = (angle + extra + np.pi) % (2*np.pi) - np.pi
            relative = (neighbors-center) @ rot(-turn).T
            for distance in (.65, .8, 1., 1.2):
                stand = center - rot(turn) @ np.array([distance, 0.])
                if np.min(np.linalg.norm(obstacles-stand, axis=1)) <= np.linalg.norm(half_base)+padding:
                    continue
                points = np.linspace([.425, 0.], [distance, 0.], 50)
                gap = np.maximum(np.abs(relative[:,None]+points)-half_base, 0.)
                if np.min(np.linalg.norm(gap, axis=2)) <= padding:
                    continue
                try:
                    route(stand, obstacles, False, self.tip, (.46,.46), verify_segments=True, retry_offset_grid=True)
                except RuntimeError:
                    continue
                return stand, turn
        return None

    def approach_transfer(self, pairs, index, stock):
        # Preserve reachable pickups before spending a long move on a blocked face.
        try:
            return super().approach_transfer(pairs, index, stock)
        except RuntimeError as exc:
            if str(exc) != "no clear approach through observed pickup rotation":
                raise
        source, _ = pairs[index]
        self.try_remote_turn = True
        try:
            self.go(self.nodes[source], "approach stock box", source, tol=.17)
            return source
        finally:
            self.try_remote_turn = False

    def go(self, target, stage, *args, **kwargs):
        from .controller import rot
        from .yor_control import PickupUnavailable
        try:
            return super().go(target, stage, *args, **kwargs)
        except PickupUnavailable as exc:
            if not getattr(self, "try_remote_turn", False) or str(exc) != "no clear approach through observed pickup rotation":
                raise
        fit = self.fit_ground_box(self.focus)
        if fit is None:
            raise PickupUnavailable("no clear approach through observed pickup rotation")
        center = fit[:2]
        observed = self.scan(CAMERAS)
        neighbors = observed[np.linalg.norm(observed-center,axis=1) > .24]
        option = self.alternate_stance(center, fit[-1], neighbors) if len(neighbors) else None
        if option is None:
            raise PickupUnavailable("no clear approach through observed pickup rotation")
        stand, turn = option
        bearing = self.angle
        stance_target = target + rot(-bearing) @ (stand + self.tip - center)
        self.transit_heading = bearing
        self.navigate(stance_target, "approach pickup stance", tol=.045)
        heading = bearing-turn
        for tick in range(100):
            self.see(tick%4==0)
            nearby = self.scan(CAMERAS)
            if len(nearby) and np.min(np.linalg.norm(nearby,axis=1)) <= .13*np.sqrt(2)+np.hypot(.258,.261)+.015:
                break
            error = (self.angle-heading+np.pi)%(2*np.pi)-np.pi
            if abs(error) < np.deg2rad(2.5):
                self.eye.turn(0);self.stop()
                self.transit_heading = self.angle
                print("approached accessible pickup face from clear turning stance",flush=True)
                return super().go(target,stage,*args,**kwargs)
            self.eye.turn(float(np.clip(error,-.22,.22)))
            self.drive(np.zeros(2),.3)
        self.eye.turn(0);self.stop()
        self.transit_heading = self.angle
        raise PickupUnavailable("no clear approach from alternate turning stance")


class YORDeferredTurningStance(YORDualHeightRig):
    controller_type = OppositeFaceStance

class ReachablePendingDelivery(OppositeFaceStance):
    def deliver(self, pairs, index):
        from .controller import rot
        from .route import route
        consider_access = getattr(self.eye, "preserve_stock_access", False)
        pending = [src for src, _ in pairs[index+1:] if src in self.nodes]
        defer = consider_access and self.restricts_stock_access(pairs[index][1], pending)
        if not defer:
            try:
                return super().deliver(pairs, index)
            except RuntimeError as exc:
                if "no clear approach" not in str(exc):
                    raise
                reason = str(exc)
        self.stop()
        self.see(True)
        order = sorted(range(index+1, len(pairs)),
                       key=lambda j: np.linalg.norm(self.relative(pairs[j][1])-self.tip))
        for j in order:
            source, original = pairs[index]
            later_source, dest = pairs[j]
            if defer and self.restricts_stock_access(dest, pending):
                continue
            center = self.relative(dest)
            obstacles = np.array([self.relative(p) for p in self.nodes.values()])
            if np.min(np.linalg.norm(obstacles-center, axis=1)) < .38:
                continue
            heading = rot(self.angle-self.plan_angle)
            other = np.array([self.relative(slot) for k, (_,slot) in enumerate(pairs)
                              if k >= index and k != j])
            gaps = np.abs((other-center-heading@self.tip)@heading)
            if np.any(np.all(gaps < self.eye.route_clearance, axis=1)):
                continue
            protected = self.deposited_clearance()
            clearance = [protected if i >= self.count else self.eye.route_clearance for i in self.nodes]
            target = dest + [.020, 0]
            try:
                route(self.relative(target)-self.tip, obstacles, True, self.tip, clearance,
                      self.eye.landmark_radius, verify_segments=True)
                self.go(target, "place relative to neighbor", tol=.039)
            except RuntimeError as exc:
                if "no clear approach" in str(exc) or str(exc) == "observed obstacles block destination stance":
                    continue
                raise
            pairs[index], pairs[j] = (source, dest), (later_source, original)
            if defer:
                print("preserved remaining stock approach by switching slot",flush=True)
            print("delivered via verified pending slot", j, flush=True)
            return dest
        if defer:
            return super().deliver(pairs, index)
        raise RuntimeError(reason)


class YORVerifiedPendingDelivery(YORDeferredTurningStance):
    controller_type = ReachablePendingDelivery


class FittedCornerNavigation(ReachablePendingDelivery):
    def brake_for_deposits(self, command, interval, *, pickup_pivot=False):
        from .boxfit import local_box
        from .perception import projection
        self.braking_box_center = None
        limited = super().brake_for_deposits(command, interval, pickup_pivot=pickup_pivot)
        if (pickup_pivot or not self.placed or not np.any(limited)
                or (self.carrying and not getattr(self.eye, "loaded_corner_fit", False))):
            return limited
        extents = np.array([.258, .261])
        braking = np.array([.40, .55])
        for camera in LOW_SIDE_VIEWS:
            rgb, depth = self.eye.observation(camera)
            red, green, blue = rgb[::4, ::4].astype(float).transpose(2, 0, 1)
            y, x = np.nonzero((red > 1.55*green) & (green > 1.25*blue) & (depth[::4, ::4] < 1.2))
            if not len(y):
                continue
            y, x = 4*y, 4*x
            z = depth[y, x]
            fx, fy, cx, cy = projection(self.eye, camera, *depth.shape)
            origin, axes = self.eye.geometry(camera)
            cloud = np.column_stack(((x+.5-cx)*z/fx, (cy-y-.5)*z/fy, -z)) @ axes.T + origin
            xy = cloud[(cloud[:,2]>.015) & (cloud[:,2]<.29), :2]
            near = xy[np.all(np.abs(np.abs(xy)-extents)<.14, axis=1)]
            if len(near)<3:
                continue
            seed = near[np.argmin(np.linalg.norm(np.maximum(abs(near)-extents, 0.), axis=1))]
            end_view = "rig_front" if seed[0]>0 else "rig_back"
            box = local_box(self.eye, seed, cameras=(camera,end_view))
            if box is None or abs(box[2]-.13)>.025:
                continue
            center, angle = box[:2], box[-1]
            box_radius = .13*(abs(np.cos(angle))+abs(np.sin(angle)))
            free = abs(center)-extents-box_radius-.015
            towards = limited*np.sign(center)
            travel = np.maximum(towards,0.)*interval + np.maximum(towards,0.)**2/(2*braking)
            if np.any(free>travel):
                continue
            caps = np.sqrt((braking*interval)**2 + 2*braking*np.maximum(free,0.))-braking*interval
            active = towards>caps+.001
            if np.any(active):
                self.braking_box_center = center.copy()
                if self.carrying and not getattr(self, "loaded_corner_logged", False):
                    print("loaded navigation limited by fitted ground box", flush=True)
                    self.loaded_corner_logged = True
                limited[active] = np.sign(center[active])*caps[active]
                if not getattr(self, "corner_guard_logged", False):
                    print("fitted ground box limited chassis corner approach", flush=True)
                    self.corner_guard_logged = True
        return limited


class YORFittedCornerNavigation(YORVerifiedPendingDelivery):
    controller_type = FittedCornerNavigation


class YORFittedBoxReplanning(YORFittedCornerNavigation):
    replan_at_fitted_box = True


class YORIdentifiedPickupObstacle(YORFittedBoxReplanning):
    check_pickup_obstacle_identity = True


class YORRecoverableTargetApproach(YORIdentifiedPickupObstacle):
    """Return exhausted target approaches to stock selection."""


class YORRearClearanceRig(YORRecoverableTargetApproach):
    """Observe the rear chassis approach with the same near-floor RGB-D geometry as the sides."""
    add_survey = "rear_clearance_rgbd"
    aliases = {**YORRecoverableTargetApproach.aliases, "clearance_back": "clearance_back"}
    clearance_cameras = (*YORRecoverableTargetApproach.clearance_cameras, "clearance_back")
    replay_cameras = (*YORRecoverableTargetApproach.replay_cameras, ("clearance_back", "后方近地"))


class YORLevelRearBracket(YORRearClearanceRig):
    """Keep the rear bracket at window height above a grounded box lid."""
    add_survey = "level_rear_rgbd"


class CorrectionLidCenter(YORLevelRearBracket.controller_type):
    def grip_zone(self, radius):
        center = super().grip_zone(radius)
        if center is None or self.correction_node is None:
            return center
        from .boxfit import grounded_lid
        from .controller import wrap
        left = grounded_lid(self.eye, center, cameras=("ego",))
        if left is None or np.linalg.norm(left[:2]-center) <= .025:
            return center
        right = grounded_lid(self.eye, center, cameras=("close",))
        if (right is None or np.linalg.norm(left[:2]-right[:2]) > .02
                or abs(wrap(left[-1]-right[-1])) > np.deg2rad(7)):
            return center
        observed = (left[:2]+right[:2])*.5
        if (np.linalg.norm(observed-self.relative(self.correction_node)) > .16
                or np.linalg.norm(observed-self.tip) >= radius
                or any(np.linalg.norm(observed-p) <= .20 for p in self.measured.values())):
            return center
        self.last_correction_center = observed.copy()
        print("recentered correction from both visible head-camera lids", flush=True)
        return observed


class YORLevelRearLidCenter(YORLevelRearBracket):
    controller_type = CorrectionLidCenter

class StockAccessDelivery(CorrectionLidCenter):
    def restricts_stock_access(self, slot, pending):
        angles = np.deg2rad(np.arange(0, 360, 5))
        directions = np.column_stack([np.cos(angles), np.sin(angles)])
        lateral = np.column_stack([-np.sin(angles), np.cos(angles)])
        def clear_views(offsets):
            x = offsets @ directions.T
            y = offsets @ lateral.T
            dx = np.maximum(np.maximum(-.75-.258-x, x+.425-.258), 0)
            dy = np.maximum(abs(y)-.261, 0)
            return np.all(np.hypot(dx,dy) > .13*np.sqrt(2)+.015, axis=0)
        for src in pending:
            center = self.nodes[src]
            if np.linalg.norm(slot-center) > 1.25:
                continue
            others = np.array([p-center for i,p in self.nodes.items() if i != src]).reshape(-1,2)
            before = clear_views(others)
            after = before & clear_views((slot-center)[None,:])
            lost = (before.reshape(4,18).sum(axis=0) >= 2) & (after.reshape(4,18).sum(axis=0) <= 1)
            if lost.sum() > len(lost)/2:
                return True
        return False


class YORStockAccessDelivery(YORLevelRearLidCenter):
    preserve_stock_access = True
    controller_type = StockAccessDelivery


class YORLoadedSideSurfaceNavigation(YORStockAccessDelivery):
    loaded_side_lids = True


class LastCorridorController(StockAccessDelivery):
    def try_last_corridor(self, target, source, obstacles, clearance, tol):
        from .controller import rot
        from .route import route
        ids = list(self.nodes)
        if source not in ids or len(ids) != len(obstacles):
            return False
        center = self.relative(target)
        obs = np.asarray(obstacles)
        others = np.delete(obs, ids.index(source), axis=0)
        padding = .13 * np.sqrt(2) + .015
        half_base = np.array([.258, .261])
        candidates = []
        for degrees in range(-180, 180, 15):
            angle = np.deg2rad(degrees)
            basis = rot(angle)
            stand = center - basis @ [.75, 0.]
            if np.linalg.norm(obs - stand, axis=1).min() <= np.linalg.norm(half_base) + padding:
                continue
            offsets = (others - center) @ basis
            # Exact distance to the rectangle swept on the final straight approach.
            dx = np.maximum.reduce([- .75 - half_base[0] - offsets[:,0],
                                    offsets[:,0] + self.tip[0] - half_base[0],
                                    np.zeros(len(others))])
            dy = np.maximum(abs(offsets[:,1]) - half_base[1], 0.)
            margin = np.hypot(dx, dy).min() - padding
            if margin > 0:
                candidates.append((margin, degrees, stand))
        for margin, degrees, stand in sorted(candidates, key=lambda c: -c[0]):
            try:
                route(stand, obs, False, self.tip, clearance, verify_segments=True, retry_offset_grid=True)
            except RuntimeError:
                continue
            bearing = self.angle
            stand_target = target + rot(-bearing) @ (stand + self.tip - center)
            self.stop()
            self.transit_heading = bearing
            self.turning_for_last = True
            try:
                print("last stock verified approach corridor", source, degrees, round(margin, 3), flush=True)
                self.navigate(stand_target, "approach pickup stance", tol=.045)
                heading = bearing - np.deg2rad(degrees)
                for tick in range(100):
                    self.see(tick % 4 == 0)
                    nearby = self.scan(CAMERAS)
                    predicted = np.array([self.relative(q) for q in self.nodes.values()])
                    if any(len(points) and np.linalg.norm(points, axis=1).min()
                           <= np.linalg.norm(half_base) + padding for points in (nearby, predicted)):
                        return False
                    error = (self.angle - heading + np.pi) % (2*np.pi) - np.pi
                    if abs(error) < np.deg2rad(2.5):
                        self.eye.turn(0)
                        self.stop()
                        self.transit_heading = self.angle
                        self.navigate(target, "approach stock box", source, tol)
                        return True
                    self.eye.turn(float(np.clip(error, -.22, .22)))
                    self.drive(np.zeros(2), .3)
                return False
            finally:
                self.eye.turn(0)
                self.stop()
                self.transit_heading = self.angle
                self.turning_for_last = False
        return False


class YORLastStockCorridor(YORLoadedSideSurfaceNavigation):
    controller_type = LastCorridorController


class YORFineDeliveryHeadings(YORLastStockCorridor):
    fine_delivery_turns = tuple(np.deg2rad(sign * degrees)
                                for degrees in range(15, 180, 15)
                                for sign in (1, -1))


class ShorterStalledPickup(LastCorridorController):
    def guard_pickup_pivot(self, command, rate, interval):
        limited, allowed_rate = super().guard_pickup_pivot(command, rate, interval)
        blocked = (command[0] < -.01 and abs(limited[0]) < .001 and
                   abs(rate) > .1 and abs(allowed_rate) < .001)
        self.blocked_pickup_ticks = getattr(self, "blocked_pickup_ticks", 0) + 1 if blocked else 0
        return limited, allowed_rate

    def adjust_stalled_pickup(self, center, goal, edge):
        self.blocked_pickup_ticks = 0
        if goal[0] <= self.tip[0] + .026:
            return goal
        observed = self.scan(CAMERAS)
        neighbors = observed[np.linalg.norm(observed-center, axis=1) > .24]
        if not len(neighbors):
            return goal
        rate = float(np.clip(1.15*edge, -.20, .20))
        for gap in (.085, .025):
            candidate = self.tip + [gap, 0.]
            if candidate[0] >= goal[0] or not self.sweep_clear(center, edge, gap, neighbors):
                continue
            command = np.clip(1.1*(center-candidate)-rate*np.array([-center[1],center[0]]), -.24,.24)
            _, allowed_rate = super().guard_pickup_pivot(command, rate, .28)
            if abs(allowed_rate) >= .5*abs(rate):
                print("shortened stalled pickup pivot", gap, flush=True)
                return candidate
        return goal


class YORShorterStalledPickup(YORFineDeliveryHeadings):
    controller_type = ShorterStalledPickup


class YORDisplacedStockLids(YORShorterStalledPickup):
    verify_displaced_stock = True


class YORRearStockSurfaceBraking(YORDisplacedStockLids):
    rear_stock_lids = True


class YORStereoStockFaces(YORRearStockSurfaceBraking):
    verify_stereo_faces = True


class YORLoadedCornerFit(YORStereoStockFaces):
    loaded_corner_fit = True


class DeliveryStallRecovery(YORLoadedCornerFit.controller_type):
    def deliver(self, pairs, index):
        from .route import route
        from .controller import rot
        try:
            return super().deliver(pairs, index)
        except RuntimeError as exc:
            if str(exc) != "loaded navigation timed out under persistent surface braking":
                raise
        self.see(True)
        source, original = pairs[index]
        pending = [src for src, _ in pairs[index+1:] if src in self.nodes]
        obs = np.array([self.relative(node) for node in self.nodes.values()])
        clearance = [self.deposited_clearance() if i >= self.count else self.eye.route_clearance for i in self.nodes]
        basis = rot(self.angle-self.plan_angle)
        feasible = []
        for j in range(index+1, len(pairs)):
            later_source, slot = pairs[j]
            center = self.relative(slot)
            if np.min(np.linalg.norm(obs-center, axis=1)) < .38 or self.restricts_stock_access(slot, pending):
                continue
            other = np.array([self.relative(v) for k, (_, v) in enumerate(pairs) if k >= index and k != j])
            if np.any(np.all(np.abs((other-center-basis@self.tip)@basis) < self.eye.route_clearance, axis=1)):
                continue
            target = slot + [.020, 0.]
            try:
                path = route(self.relative(target)-self.tip, obs, True, self.tip, clearance,
                             self.eye.landmark_radius, verify_segments=True)
            except RuntimeError:
                continue
            move = next((q for q in path[:-1] if np.linalg.norm(q) >= .075), path[-1])
            length = np.linalg.norm(move)
            if length < .039:
                continue
            direction = move / length
            cmd = np.clip(direction * min(.31, max(.09, .95*length)), -.14, .14)
            progress = self.brake_for_deposits(cmd,.30) @ direction
            if progress >= .04:
                feasible.append((progress,j))
        if not feasible:
            raise RuntimeError("no pending delivery slot with a clear departure after braking")
        _,j = max(feasible)
        later_source, slot = pairs[j]
        print("departing toward alternate slot after loaded braking timeout",j,flush=True)
        self.go(slot+[.020,0.], "place relative to neighbor", tol=.039)
        pairs[index],pairs[j] = (source,slot),(later_source,original)
        return slot


class YORLoadedStallDeparture(YORLoadedCornerFit):
    controller_type = DeliveryStallRecovery
    recover_delivery_stall = True
