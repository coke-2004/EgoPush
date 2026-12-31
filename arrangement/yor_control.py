"""Visual control for the short-reach arms and actively steered head on YOR."""
import numpy as np
from .boxfit import local_box
from .perception import face
from .controller import Controller,pivot,rot,wrap


class PickupUnavailable(RuntimeError):
    """The robot reached the stock stance but cannot see the expected cube."""


class YORController(Controller):
    def fit_ground_box(self,seed):
        neighbors=()
        if self.carrying and self.measured:
            neighbors=[self.relative(point) for point in self.nodes.values()]
        return local_box(self.eye,seed,neighbors=neighbors)

    def grip_zone(self,radius):
        rough=super().grip_zone(radius)
        seed=self.tip if rough is None else rough
        fit=self.fit_ground_box(seed)
        if fit is not None and np.linalg.norm(fit[:2]-self.tip)<radius:
            return fit[:2]
        return rough

    def ground(self):
        seed=getattr(self,'focus',self.tip)
        fit=self.fit_ground_box(seed)
        if fit is None:return super().ground()
        return fit[:2],wrap(fit[-1])

    def go(self,target,stage,*args,**kwargs):
        if stage!='approach stock box':return super().go(target,stage,*args,**kwargs)
        if not hasattr(self,'plan_angle'):self.plan_angle=self.angle
        self.release=self.eye.release
        offset=rot(-self.angle)@np.array([.20,0.])
        try:
            self.navigate(target-offset,'approach pickup stance',tol=.075)
        except RuntimeError as exc:
            if 'no clear approach' not in str(exc):raise
            super().go(target,stage,*args,**kwargs)
        self.focus=self.relative(target)
        self.eye.look(0,1.10)
        near=self.fit_ground_box(self.focus)
        if near is None:
            sightings=self.scan(self.eye.grasp_cameras)
            if not any(np.linalg.norm(p-self.focus)<.21 for p in sightings):
                # An old object relation can predict a stance beside empty floor.
                # Refresh from independent visible boxes before selecting new stock.
                self.see(True)
                self.focus=self.relative(target)
                if self.fit_ground_box(self.focus) is None:
                    raise PickupUnavailable("stock box not visible at the observed approach stance")

    def approach_transfer(self,pairs,index,stock):
        try:
            return super().approach_transfer(pairs,index,stock)
        except RuntimeError as exc:
            if not isinstance(exc,PickupUnavailable) and "no clear approach" not in str(exc):raise
            reason=str(exc)
        # Boxes are interchangeable. If a pickup stance is blocked, keep the
        # slot order and choose another reachable stock box for this slot.
        self.stop()
        self.see(True)
        original,slot=pairs[index]
        radius=self.eye.landmark_radius
        alternatives=sorted(range(index+1,len(pairs)),
                            key=lambda k:np.linalg.norm(self.relative(self.nodes[pairs[k][0]])-self.tip))
        reorder = getattr(self.eye, "defer_occupied_slot", False) and any(
            np.linalg.norm(self.nodes[i]-slot)<.36 for i in stock)
        for defer in ((False,True) if reorder else (False,)):
            for future in alternatives:
                source,later_slot=pairs[future]
                destination=later_slot if defer else slot
                remaining=[point for i,point in self.nodes.items() if i!=source]
                if min(np.linalg.norm(p-self.nodes[source]) for p in remaining)>=radius:continue
                if any(np.linalg.norm(self.nodes[i]-destination)<.36 for i in stock if i!=source):continue
                if any(all(np.linalg.norm(self.nodes[i]-p)>=radius for p in
                           [destination]+[v for j,v in self.nodes.items() if j!=source and j!=i])
                       for i in stock if i!=source):continue
                try:self.go(self.nodes[source],"approach stock box",source,tol=.17)
                except RuntimeError as exc:
                    if isinstance(exc,PickupUnavailable) or "no clear approach" in str(exc):continue
                    raise
                if defer:
                    pairs[index],pairs[future]=pairs[future],pairs[index]
                    print("deferred occupied destination; selected pending transfer",source,flush=True)
                else:
                    pairs[index]=(source,slot)
                    pairs[future]=(original,later_slot)
                    print("observed pickup route blocked; selected stock",source,flush=True)
                return source
        raise RuntimeError(reason)

    def secure(self):
        self.eye.look(0,1.10)
        p,edge=self.ground()
        origin=self.angle;first=edge
        self.pivot_node=self.nodes[self.reference]+rot(-self.angle)@(p-self.last)
        # A release can leave a correctly oriented cube between the hands.
        # Move back to a turning stance only when an appreciable turn is needed.
        goal=self.tip+[.17,0.] if abs(edge)>np.deg2rad(3) else p.copy()
        selected = getattr(self, "pickup_alignment", None) if self.stage != "regrasp and replace" else None
        if selected is not None:
            turn, standoff = selected
            edge += round((turn-edge)/(np.pi/2)) * (np.pi/2)
            first = edge
            goal = self.tip + [standoff, 0.] if abs(edge)>np.deg2rad(3) else p.copy()
        if (self.stage == "regrasp and replace" and abs(edge)>np.deg2rad(3)
                and hasattr(self, "correction_standoff")):
            goal = self.tip + [self.correction_standoff(p, edge), 0.]
        try_alternative = getattr(self, "unblocked_pickup_face", None)
        if try_alternative:
            self.blocked_pivot_ticks = 0
        for tick in range(50):
            if try_alternative and self.blocked_pivot_ticks >= 4 and self.stage != "regrasp and replace":
                alternative = try_alternative(p, edge)
                try_alternative = None
                if alternative is not None:
                    turn, gap = alternative
                    first += turn - edge
                    edge = turn
                    goal = self.tip + [gap, 0.]
                    selected = alternative
            self.angle+=wrap(origin+edge-first-self.angle)
            self.last=p+rot(self.angle)@(self.nodes[self.reference]-self.pivot_node)
            if abs(edge)<np.deg2rad(1.8) and np.linalg.norm(p-goal)<.035:break
            pivot(self,p,goal,edge)
            self.focus=p
            p,measured_edge=self.ground()
            edge = edge + wrap(measured_edge-edge) if selected is not None else measured_edge
        self.eye.turn(0);self.stop()
        if selected is not None:
            self.pickup_alignment = None
        self.focus=self.tip
        self.lift_centered()

    def lift_centered(self):
        """Hand off the final approach to stationary neighbors if close vision stalls."""
        self.eye.turn(0)
        self.eye.look(0,1.10)
        best=np.inf
        stalled=0
        for _ in range(40):
            p=self.grip_zone(.70)
            if p is None:break
            delta=p-(self.tip-[.025,0])
            distance=np.linalg.norm(delta)
            if distance<.012:
                self.stop()
                self.stage="lift"
                if self.grip():return
                self.eye.release()
                break
            if distance<best-.007:
                best=distance
                stalled=0
            else:
                stalled+=1
                if stalled>=5:break
            self.drive(np.clip(.86*delta,-.16,.16),.25)
        self.stop()
        self.pick_using_neighbors()

    def pick_using_neighbors(self):
        # Reobserve from outside the grasp area. Reversing makes the front face
        # visible again when two adjacent boxes merge behind the open fingers.
        for attempt in range(2):
            self.see(True)
            obstacles=list(self.measured.values())
            if any(-.68<p[0]<-.12 and abs(p[1])<.45 for p in obstacles):break
            self.eye.turn(0)
            self.eye.drive([-.12,0],1.9)
            self.stop()
            self.eye.look(0,.90)
            rough=self.grip_zone(.78)
            if rough is None:continue
            self.see(True)
            # Use only independently observed landmarks, never the target itself.
            def anchors():
                return [(i,p) for i,p in self.measured.items()
                        if np.linalg.norm(self.nodes[i]-target_node)>.55]
            target_node=self.nodes[self.reference]+rot(-self.angle)@(rough-self.last)
            if len(anchors())<2:continue
            goal=self.tip-[.025,0]
            for tick in range(32):
                self.see(tick%6==0)
                support=anchors()
                if len(support)<2:
                    self.see(True)
                    support=anchors()
                    if len(support)<2:break
                proposals=np.array([p+rot(self.angle)@(target_node-self.nodes[i]) for i,p in support])
                predicted=np.median(proposals,axis=0)
                if np.median(np.linalg.norm(proposals-predicted,axis=1))>.10:break
                delta=predicted-goal
                if np.linalg.norm(delta)<.014:
                    self.stop()
                    self.stage="lift"
                    if self.grip():return
                    self.eye.release()
                    break
                self.drive(np.clip(.92*delta,-.17,.17),.29)
            self.stop()
        raise RuntimeError(f"grasp not confirmed after visual reacquisition at {self.placed}")

    def accept_release_angle(self, degrees):
        return abs(degrees) <= 3.8

    def checked_release(self):
        slot_view = getattr(self, "release_slot_view", self.relative)
        correction=np.zeros(2)
        if getattr(self.eye,"learn_release_offset",False):
            history=getattr(self,"release_offsets",[])
            if history:
                correction=rot(-self.angle)@np.median(history,axis=0)
        yaw_correction=0.
        yaw_history=[]
        for attempt in range(9):
            self.eye.look(0,1.0)
            for tick in range(50):
                self.see(tick%8==0)
                held=local_box(self.eye,self.tip,raised=True)
                if held is not None:
                    p,edge=held[:2],wrap(held[-1])
                else:
                    p=self.tip-[.025,0]
                    try:edge=face(self.eye,p,raised=True)
                    except RuntimeError:edge=self.angle-self.plan_angle
                error=wrap(self.angle-self.plan_angle-edge+yaw_correction)
                delta=slot_view(self.slot+correction)-p
                if abs(error)<np.deg2rad(1.4) and np.linalg.norm(delta)<.025:break
                rate=np.clip(1.1*error,-.15,.15)
                self.eye.turn(rate)
                self.drive(np.clip(1.25*delta-rate*np.array([-p[1],p[0]]),-.20,.20),.34)
            self.eye.turn(0);self.stop();self.eye.release();self.eye.look(0,1.1);self.see(True)
            self.focus=self.tip
            p,yaw=self.ground()
            residual=rot(-self.angle)@(slot_view(self.slot)-p)
            # Positive chassis rotation reduces box-frame bearing to a stationary target.
            angular=wrap(self.angle-self.plan_angle-yaw)
            print('release feedback',attempt+1,'offset cm',np.round(100*residual,1),'angle deg',round(np.rad2deg(angular),2),'align ticks',tick+1,flush=True)
            if (attempt==0 and getattr(self.eye,"learn_release_offset",False)
                    and np.linalg.norm(residual)<.13 and len(self.measured)>=2):
                # Reconstruct the offset the first release would have had
                # without feedforward, in the axes of the hands at release.
                sample=rot(self.angle)@(residual+correction)
                if np.linalg.norm(sample)<.13:
                    self.release_offsets=[*getattr(self,"release_offsets",[])[-4:],sample]
            if np.linalg.norm(residual)<=.075 and self.accept_release_angle(np.rad2deg(angular)):return
            correction+=.8*residual
            correction*=min(1.,.17/max(.001,np.linalg.norm(correction)))
            # When successive physical releases bracket the desired edge angle,
            # interpolate between the tested commands instead of overshooting again.
            yaw_history=[(u,e) for u,e in yaw_history if abs(u-yaw_correction)>np.deg2rad(.35)]
            yaw_history.append((yaw_correction,angular))
            brackets=[(hi-lo,lo,hi,elo,ehi) for lo,elo in yaw_history for hi,ehi in yaw_history
                      if hi>lo and elo>0 and ehi<0]
            if brackets:
                _,lo,hi,elo,ehi=min(brackets)
                yaw_correction=lo+(hi-lo)*np.clip(elo/(elo-ehi),.25,.75)
            else:
                yaw_correction=np.clip(yaw_correction+.65*angular,-.16,.16)
            if attempt<8:
                self.correct_released_box(p)
        raise RuntimeError("box outside visual placement tolerance after nine feedback corrections")

    def correct_released_box(self, center):
        self.stage = 'regrasp and replace'
        self.secure()
        self.restore()
        self.stage = 'release'

class YORLocalViewController(YORController):
    """Keep the current view while the box graph still supplies reliable matches."""

    def see(self,full=False):
        if self.discovery:
            return super().see(full)
        # The shared matcher requests a larger scan recursively when the
        # local view alone cannot establish the box identities.
        if getattr(self,"matching_local",False):
            return super().see(True)
        self.matching_local=True
        saved=self.preferred
        self.preferred="local_views"
        try:
            return super().see(False)
        finally:
            self.matching_local=False
            self.preferred=saved

    def scan(self,names):
        if tuple(names)!=("local_views",):
            return super().scan(names)
        views=getattr(self.eye,"tracking_cameras",("ego","left_wrist","right_wrist"))
        points=super().scan(views)
        if len(points)>=3 or not self.measured:
            return points
        # Pick a head bearing that can show several stationary landmarks
        # in one exposure. Bearings are in the current observed box frame.
        keys=list(self.nodes)
        xy=np.array([self.relative(self.nodes[k]) for k in keys])
        dist=np.linalg.norm(xy,axis=1)
        xy=xy[(dist>.65)&(dist<3.8)]
        if not len(xy):
            return points
        bearings=np.arctan2(xy[:,1],xy[:,0])
        pans=np.clip(bearings,-2.12,2.12)
        current=self.eye.d.joint("head_pan_joint").qpos.item()
        difference=(bearings[None,:]-pans[:,None]+np.pi)%(2*np.pi)-np.pi
        support=(abs(difference)<.58).sum(axis=1)
        best=np.argmax(support-.35*abs(pans-current))
        if support[best]<2:
            return points
        self.eye.look(pans[best],self.eye.travel_pitch)
        return super().scan(views)


class YORHandViewController(YORLocalViewController):
    """Return to a requested hand inspection view after landmark acquisition."""

    def see(self,full=False):
        # The same stereo head observes both the load and distant landmarks.
        # A landmark search must not change the next hand measurement's view.
        with self.eye.scanning():
            return super().see(full)


class YORLidController(YORLocalViewController):
    def fit_ground_box(self,seed):
        fit=super().fit_ground_box(seed)
        if fit is not None:return fit
        from .boxfit import grounded_lid
        return grounded_lid(self.eye,seed)


class YORLidHandController(YORLidController):
    def see(self,full=False):
        # A landmark look temporarily borrows the stereo head. Complete it
        # before handing the head back to close-range visual manipulation.
        with self.eye.scanning():
            return super().see(full)


class YORRouteRescanController(YORLidHandController):
    def rescan_route(self):
        self.stop()
        # Force the complete native-head sweep instead of accepting the
        # same locally plausible correspondences after progress has stalled.
        YORController.see(self,True)


class YORCompactRegraspController(YORRouteRescanController):
    def secure(self):
        if self.stage != "regrasp and replace":
            return super().secure()
        original_grip = self.grip
        self.grip = self.eye.grip_for_correction
        try:
            return super().secure()
        finally:
            self.grip = original_grip


class YORAdaptiveSweepController(YORCompactRegraspController):
    def sweep_sufficient(self, points):
        """End a transit reacquisition once distinct neighbors agree on motion."""
        travel = {"approach pickup stance", "approach stock box", "place relative to neighbor"}
        if self.discovery or self.stage not in travel or len(points) < 3:
            return False
        expected = np.array([self.relative(node) for node in self.nodes.values()])
        seen = np.asarray(points)
        displacement = seen[:, None, :] - expected
        nearby = np.linalg.norm(displacement, axis=2) < .25
        # Both ends must have an unambiguous partner in the last local frame.
        i, j = np.where(nearby & (nearby.sum(1)[:, None] == 1)
                        & (nearby.sum(0)[None, :] == 1))
        if len(i) < 3:
            return False
        shifts = displacement[i, j]
        agree = np.linalg.norm(shifts - np.median(shifts, axis=0), axis=1) < .055
        anchors = seen[i[agree]]
        return (len(anchors) >= 3 and
                np.max(np.linalg.norm(anchors[:, None] - anchors, axis=2)) > .9)


class YORStockRefreshController(YORAdaptiveSweepController):
    def observed_replacement(self, source):
        # Re-register against independent known boxes, then inspect all detections.
        self.rescan_route()
        anchors = [i for i in self.measured if i != source]
        if source in self.measured or len(anchors) < 3:
            return None
        points = self.scan(self.all_cameras)
        offsets = [self.measured[i] - rot(self.angle) @ self.nodes[i] for i in anchors]
        shift = np.median(offsets, axis=0)
        if np.max(np.linalg.norm(offsets-shift, axis=1)) > .10:
            return None
        candidates = []
        for point in points:
            local = rot(-self.angle) @ (point-shift)
            distances = {i: np.linalg.norm(local-node) for i,node in self.nodes.items()}
            other = min(v for i,v in distances.items() if i != source)
            if other > .42 and distances[source] + .20 < other:
                candidates.append(local)
        return candidates[0] if len(candidates) == 1 else None

    def go(self, target, stage, *args, **kwargs):
        try:
            return super().go(target, stage, *args, **kwargs)
        except PickupUnavailable:
            if stage != "approach stock box" or not args or not 0 <= args[0] < self.count:
                raise
            source = args[0]
            self.stop()
            first = self.observed_replacement(source)
            if first is None:
                raise
            second = self.observed_replacement(source)
            if second is None or np.linalg.norm(first-second) > .09:
                raise
        # The matched anchors exclude the missing source, so its old coordinates
        # can now be replaced without moving the neighborhood frame.
        self.nodes[source] = (first+second)/2
        print("refreshed stock from two neighborhood scans", source, flush=True)
        return super().go(self.nodes[source], stage, *args, **kwargs)
