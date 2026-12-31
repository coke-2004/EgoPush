"""Control using only body-frame RGB-D observations and robot commands."""
from contextlib import nullcontext
import math
import numpy as np
from scipy.optimize import linear_sum_assignment
from .perception import face
from .planning import plan
from .route import route
from .robot import CAMERAS
def rot(theta):
    c,s=np.cos(theta),np.sin(theta)
    return np.array([[c,-s],[s,c]])
def wrap(angle):return (angle+np.pi/4)%(np.pi/2)-np.pi/4
def pivot(policy,p,goal,error, *, loaded_restore=False):
    rate=float(np.clip(1.15*error,-.20,.20))
    translation=1.1*(p-goal)-rate*np.array([-p[1],p[0]])
    command = np.clip(translation, -.24, .24)
    if hasattr(policy, "guard_pickup_pivot") and not policy.carrying:
        command, rate = policy.guard_pickup_pivot(command, rate, .28)
    if loaded_restore and getattr(policy.eye, "brake_loaded_restore", False):
        # Restore rotates around the hands. Scale both components of that
        # twist so a slowed chassis still follows the same pivot geometry.
        limited = policy.brake_for_deposits(command, .28)
        moving = np.abs(command) > 1e-8
        if moving.any():
            scale = float(np.clip(np.min(limited[moving] / command[moving]), 0., 1.))
            if scale < .99 and not getattr(policy, "logged_restore_brake", False):
                print("loaded restore limited by observed box surface", flush=True)
                policy.logged_restore_brake = True
            command *= scale
            rate *= scale
    policy.eye.turn(rate)
    policy.drive(command, .28)
class DroppedBox(RuntimeError):
    pass

class Controller:
    def __init__(self,robot,design):
        self.eye=robot
        self.discovery_cameras=getattr(robot,"discovery_cameras",CAMERAS)
        self.all_cameras=getattr(robot,"all_cameras",(*CAMERAS,"ego","left","right","rear","close"))
        self.tip=robot.tip
        self.design=design
        self.count=len(design)
        self.drive,self.stop,self.grip,self.release=robot.drive,robot.stop,robot.grip,robot.release
        self.placed=0;self.stage="start";self.sensor="ego";self.carrying=False

    def scan(self, names):
        points=[];counts={}
        if hasattr(self.eye,"scan_order"):
            names=self.eye.scan_order(names)
        with getattr(self.eye,"scanning",nullcontext)():
            for name in names:
                self.sensor=name
                observed=self.eye.visible(name);counts[name]=len(observed)
                for p in observed:
                    if self.carrying and np.linalg.norm(p-self.tip)<.40:continue
                    if all(np.linalg.norm(p-q)>.24 for q in points):points.append(p)
                if (len(names)>1 and getattr(self,"matching_local",False)
                        and hasattr(self,"sweep_sufficient") and self.sweep_sufficient(points)):
                    break
        if len(names)>1:self.best_camera=max(counts,key=counts.get)
        return np.asarray(points).reshape(-1,2)
    def see(self, full=False):
        eyes=self.discovery_cameras if self.discovery else self.all_cameras
        pts=self.scan(eyes if full else [self.preferred])
        if not self.nodes:
            if not len(pts):raise RuntimeError("no cube in first scan")
            self.reference=0
            self.last=pts[0].copy()
            for i,p in enumerate(pts):self.nodes[i]=p-self.last
            self.next_id=len(pts)
            self.measured=dict(enumerate(pts))
            return
        ids=list(self.nodes)
        anchor=self.nodes[self.reference]
        expected=self.last+(np.array([self.nodes[i] for i in ids])-anchor)@rot(self.angle).T
        delta=pts[None,:,:]-expected[:,None,:]
        cost=np.linalg.norm(delta,axis=-1)
        # Vote on compatible box-to-box displacements. A single nearby blob
        # cannot rename the rest of the neighborhood when the view changes.
        shifts=delta[cost<1.0]
        if len(shifts):
            diff=np.linalg.norm(delta[None]-shifts[:,None,None,:],axis=-1)
            residual=diff.min(axis=2)
            inlier=residual<.18
            score=inlier.sum(1)-np.minimum(residual,.18).sum(1)*.40-1.2*np.linalg.norm(shifts,axis=1)
            shift=shifts[np.argmax(score)]
            cost=np.linalg.norm(delta-shift,axis=-1)
        rr,cc=linear_sum_assignment(cost)
        pairs=[(ids[i],j) for i,j in zip(rr,cc) if cost[i,j]<.26]
        if len(pairs)<3 and not full:
            # Two well separated landmarks can constrain a short motion if
            # both agree on its displacement and each has a unique match.
            reliable=False
            if len(pairs)==2 and getattr(self.eye,'track_pairs',False) and not self.discovery:
                rows=[ids.index(i) for i,j in pairs]
                cols=[j for i,j in pairs]
                motion=delta[rows,cols]
                reliable=(np.linalg.norm(pts[cols[0]]-pts[cols[1]])>.75
                          and np.linalg.norm(motion[0]-motion[1])<.055
                          and np.max(np.linalg.norm(motion,axis=1))<.19
                          and np.all((np.linalg.norm(delta[:,cols],axis=-1)<.29).sum(0)==1))
            if not reliable:return self.see(True)
        if not pairs:
            # Body-mounted views change when the head turns and the wrists move.
            # Stop and revisit the last measured bearing if all landmarks disappear.
            if getattr(self,"searching",False):
                raise RuntimeError(f"lost box neighborhood at {self.stage} ({self.placed})")
            self.searching=True
            try:
                if hasattr(self, "inspect_missing_neighbors"):
                    try:
                        self.inspect_missing_neighbors()
                        return
                    except RuntimeError as exc:
                        if "lost box neighborhood" not in str(exc):
                            raise
                v=self.last/max(.001,np.linalg.norm(self.last))
                self.stop()
                for pan in (.54,-.54,0):
                    self.eye.look(pan,.64)
                    try:self.see(True);return
                    except RuntimeError:pass
                    self.drive(.18*v,.38);self.stop()
                raise RuntimeError(f"lost box neighborhood at {self.stage} ({self.placed})")
            finally:self.searching=False
        observed={i:pts[j] for i,j in pairs}
        angles=[]
        for a,(i,j) in enumerate(pairs):
            for k,l in pairs[:a]:
                v=self.nodes[i]-self.nodes[k];w=pts[j]-pts[l]
                if np.linalg.norm(v)<.9 or abs(np.linalg.norm(v)-np.linalg.norm(w))>.14:continue
                angle=math.atan2(v[0]*w[1]-v[1]*w[0],v@w)
                if abs(angle-self.angle)<.18:angles.append(angle)
        if angles:self.angle=.35*self.angle+.65*np.median(angles)
        offsets=np.array([observed[i]-rot(self.angle)@self.nodes[i] for i in observed])
        consensus=np.median(offsets,axis=0)
        self.reference=min(observed,key=lambda i:np.linalg.norm(observed[i]-rot(self.angle)@self.nodes[i]-consensus)+.004*np.linalg.norm(observed[i]))
        self.last=observed[self.reference]
        self.measured=observed
        if self.discovery and len(observed)>=4:
            for i,p in observed.items():
                if i==self.reference:continue
                local=self.nodes[self.reference]+rot(-self.angle)@(p-self.last)
                if np.linalg.norm(self.nodes[i]-local)<.18:
                    self.nodes[i]=.87*self.nodes[i]+.13*local
        if full and self.discovery and len(pairs)>=3:
            for j,p in enumerate(pts):
                if min(np.linalg.norm(p-self.relative(q)) for q in self.nodes.values())>.50:
                    self.nodes[self.next_id]=self.nodes[self.reference]+rot(-self.angle)@(p-self.last)
                    self.measured[self.next_id]=p
                    self.next_id+=1
        if full:self.preferred=self.best_camera
        for i,p in observed.items():
            self.hits[i]=self.hits.get(i,0)+1
            if i not in self.first_bearing:self.first_bearing[i]=p.copy()
            if np.linalg.norm(p-self.first_bearing[i])>.22:self.distinct_views.add(i)
        if self.discovery and full:
            for i in list(self.nodes):
                if i in observed or i==self.reference:continue
                if any(np.linalg.norm(self.nodes[i]-self.nodes[j])<.42 for j in observed):
                    del self.nodes[i];self.hits.pop(i,None);self.distinct_views.discard(i)
    def confirmed(self):
        return sum(self.hits.get(i,0)>=3 and i in self.distinct_views for i in self.nodes)
    def grip_zone(self,radius):
        # Head, navigation, and lower front camera see different faces of a
        # close cube. At release a neighboring stroke can occlude any one view.
        for cam in getattr(self.eye,"grasp_cameras",("ego","close","scan_front")):
            self.sensor=cam
            near=[p for p in self.eye.visible(cam) if np.linalg.norm(p-self.tip)<radius]
            if near:return min(near,key=lambda p:np.linalg.norm(p-self.tip))
        return None
    def relative(self, target):
        proposals=[p+rot(self.angle)@(target-self.nodes[i]) for i,p in self.measured.items()]
        return np.median(proposals,axis=0)
    def navigate(self, target, stage, exclude=None, tol=.055):
        self.stage=stage
        corners=[]
        rescanned=False
        previous=np.zeros(2)
        previous_distance=np.inf;stalled=0;replans=0
        corner_obstacles = []
        corner_brakes = 0
        corner_replans = 0
        target_braked_this_leg = False
        for tick in range(420):
            self.see(tick%11==0)
            if stage=="survey scattered boxes" and self.confirmed()>=self.count:
                self.stop();return
            if not corners:
                direct=self.relative(target)-self.tip
                obstacles=[self.relative(q) for q in self.nodes.values()]
                if hasattr(self, "observed_route_obstacles"):
                    obstacles = self.observed_route_obstacles(obstacles)
                clearance=getattr(self.eye,"route_clearance",(.55,.49))
                if hasattr(self.eye,"neighbor_clearance") and not self.discovery:
                    protected = self.deposited_clearance() if hasattr(self, "deposited_clearance") else self.eye.neighbor_clearance
                    clearance=[clearance if i == exclude or
                               (getattr(self.eye,"protect_completed_only",False) and i < self.count)
                               else protected for i in self.nodes]
                if corner_obstacles:
                    obstacles = list(obstacles) + [self.relative(point) for point in corner_obstacles]
                    clearance = list(clearance) + [(.46, .46)] * len(corner_obstacles)
                try:local=route(direct,obstacles,self.carrying,self.tip,clearance,getattr(self.eye,"landmark_radius",None) if self.carrying else None, verify_segments=(getattr(self.eye,"verify_loaded_segments",False) if self.carrying else
                    getattr(self.eye,"verify_empty_segments",False) and self.placed>0 and stage in ("approach stock box","approach pickup stance")),
                    retry_offset_grid=getattr(self.eye,"retry_offset_grid",False))
                except RuntimeError as exc:
                    if hasattr(self,"rescan_route") and not rescanned:
                        self.rescan_route()
                        rescanned=True
                        continue
                    if (stage == "approach stock box" and not self.carrying
                            and self.placed == self.count - 1 and not corner_obstacles
                            and hasattr(self, "try_last_corridor") and not getattr(self, "turning_for_last", False)):
                        if self.try_last_corridor(target, exclude, obstacles, clearance, tol):
                            return
                    raise RuntimeError("no clear approach: "+stage) from exc
                corners=[target+rot(-self.angle)@(p-direct) for p in local[:-1]]+[target]
                previous_distance=np.inf;stalled=0
            final=len(corners)==1
            p=self.relative(corners[0])
            if final and exclude in self.measured and stage=="approach stock box":p=self.measured[exclude]
            error=p-self.tip
            distance=np.linalg.norm(error)
            if distance<(tol if final else .075):
                corners.pop(0)
                previous_distance=np.inf;stalled=0
                if not final:continue
                self.stop()
                if self.carrying:
                    self.see(True)
                    if np.linalg.norm(self.relative(target)-self.tip)>tol+.023 and replans<4:
                        replans+=1;previous=np.zeros(2);continue
                return
            stalled=stalled+1 if distance>previous_distance-.014 else 0
            previous_distance=distance
            if stalled>=18 and hasattr(self,"rescan_route"):
                if rescanned and stage=="approach pickup stance":
                    raise RuntimeError("no clear approach: "+stage)
                if not rescanned:
                    self.rescan_route()
                    rescanned=True
                    corners.clear();previous=np.zeros(2);continue
            if stalled >= 18 and replans >= 4 and target_braked_this_leg:
                self.stop()
                print("stalled at confirmed target after replanning", flush=True)
                raise RuntimeError("no clear approach: "+stage)
            if stalled>=18 and replans<4:
                corners.clear();replans+=1;self.stop();previous=np.zeros(2);continue
            move=error
            if self.carrying and tick%5==0 and not any(self.eye.visible(cam,True) for cam in getattr(self.eye,"load_cameras",("close",))):
                self.stop();self.eye.look(0,.90)
                if not (self.eye.visible("ego",True) or self.eye.visible("close",True)):
                    raise DroppedBox("carried box left hands")
                self.eye.look(0,getattr(self.eye,"travel_pitch",-.345))
            self.eye.turn(np.clip(.85*(self.angle-getattr(self,"transit_heading",0.)),-.13,.13))
            speed=min(.31 if self.carrying else .44,max(.09,.95*np.linalg.norm(move)))
            command=move*speed/max(.001,np.linalg.norm(move))
            command=previous+np.clip(command-previous,-.14,.14)
            if hasattr(self, "brake_for_deposits"):
                command = self.brake_for_deposits(command, .30)
            if getattr(self.eye, "replan_at_fitted_box", False) and stage in ("approach stock box", "approach pickup stance"):
                local_box_center = self.braking_box_center
                if (local_box_center is not None and exclude is not None and
                        stage == "approach stock box" and getattr(self.eye, "check_pickup_obstacle_identity", False)):
                    planned_center = self.relative(target)
                    handoff_error = np.linalg.norm(local_box_center-planned_center)
                    if handoff_error <= .13:
                        others = [self.relative(node) for i,node in self.nodes.items() if i != exclude]
                        if all(np.linalg.norm(point-local_box_center) > handoff_error+.13 for point in others):
                            # The route already models this pickup with the target clearance.
                            # Keep the physical brake active during the final approach.
                            if not getattr(self, "target_brake_logged", False):
                                print("retained target clearance for confirmed pickup obstacle", flush=True)
                                self.target_brake_logged = True
                            target_braked_this_leg = True
                            local_box_center = None
                corner_brakes = corner_brakes + 1 if local_box_center is not None else 0
                if corner_brakes >= 4:
                    self.stop()
                    if corner_replans >= 4:
                        raise RuntimeError("no clear approach: "+stage)
                    # Store the new obstacle in the same relative layout as the waypoints.
                    point = target + rot(-self.angle) @ (local_box_center-self.relative(target))
                    corner_obstacles = [old for old in corner_obstacles if np.linalg.norm(old-point)>.24]
                    corner_obstacles.append(point)
                    corner_replans += 1
                    corner_brakes = 0
                    corners.clear()
                    previous = np.zeros(2)
                    print("replanned pickup around fitted box", corner_replans, flush=True)
                    continue
            previous=command
            self.drive(command,.30)
        if target_braked_this_leg:
            self.stop()
            print("confirmed target approach exhausted", flush=True)
            raise RuntimeError("no clear approach: "+stage)
        raise RuntimeError(f"{stage} timeout {self.placed}, error={error.round(2)}")
    def lift_centered(self):
        self.eye.turn(0)
        secured=False
        for offset in (-.025,-.048,.0,-.035):
            self.eye.look(0,1.1)
            for _ in range(40):
                self.sensor="ego"
                p=self.grip_zone(.66)
                if p is None:
                    self.eye.look(0,.75);p=self.grip_zone(.74)
                    if p is None:break
                e=p-self.tip-[offset,0]
                if np.linalg.norm(e)<.012:
                    self.stop();self.stage="lift";secured=self.grip()
                    if not secured:self.release()
                    break
                self.drive(np.clip(.86*e,-.16,.16),.25)
            if secured:break
        if not secured:raise RuntimeError(f"grasp not confirmed at {self.placed}")
    def recover_box(self):
        self.carrying=False
        self.release()
        self.see(True)
        candidates=self.scan(self.all_cameras if hasattr(self.eye,"all_cameras") else ("ego","close",*CAMERAS))
        others=np.array([self.relative(q) for q in self.nodes.values()])
        loose=[p for p in candidates if np.min(np.linalg.norm(others-p,axis=1))>.32]
        if not loose:raise RuntimeError("dropped cube not separable from neighbors")
        lost=min(loose,key=lambda p:np.linalg.norm(p-self.tip))
        if np.linalg.norm(lost-self.tip)>1.4:raise RuntimeError("dropped cube identity ambiguous")
        q=self.nodes[self.reference]+rot(-self.angle)@(lost-self.last)
        self.nodes[-1]=q
        self.go(q,"approach stock box",-1,tol=.17)
        self.secure()
        self.carrying=True;self.see(True)
        if self.reference==-1:raise RuntimeError("no remaining anchor after regrasp")
        del self.nodes[-1];self.measured.pop(-1,None)
    def approach_transfer(self,pairs,index,stock):
        source,_=pairs[index]
        self.go(self.nodes[source],"approach stock box",source,tol=.17)
        return source

    def deliver(self, pairs, index):
        slot = pairs[index][1]
        self.go(slot + [.020, 0], "place relative to neighbor", tol=.039)
        return slot

    def run(self):
        self.hits={};self.first_bearing={};self.distinct_views=set();self.nodes={};self.angle=0.;self.preferred=self.discovery_cameras[0];self.discovery=True
        self.see(True)
        # Inspect the outer boundary, where the wheels have room to pass.
        # Follow adjacent points around the observed perimeter, starting
        # with the closest outside vantage instead of crossing unknown clutter.
        directions=np.array([[np.cos(a),np.sin(a)] for a in np.arange(16)*np.pi/8])
        def vantage(direction,rad):
            points=np.array(list(self.nodes.values()))
            return points[np.argmax(points@direction)]+rad*direction
        first=min(range(16),key=lambda i:np.linalg.norm(self.relative(vantage(directions[i],1.15))))
        for j in range(48):
            if self.confirmed()>=self.count:break
            v=directions[(first+j)%16]
            stand=vantage(v,1.15+.12*(j//16))
            try:self.go(stand+self.tip,"survey scattered boxes",tol=.25)
            except RuntimeError as exc:
                if "clear approach" not in str(exc) and "timeout" not in str(exc):raise
            self.see(True)
        if self.confirmed()<self.count:raise RuntimeError(f"survey confirmed {self.confirmed()} distinct boxes")
        keep=sorted((i for i in self.nodes if i in self.distinct_views),key=lambda i:-self.hits.get(i,0))[:self.count]
        coordinates=[self.nodes[i] for i in keep]
        valid={i:p for i,p in self.measured.items() if i in keep}
        if not valid:raise RuntimeError("no confirmed survey anchor")
        ref=next(iter(valid))
        self.reference=keep.index(ref);self.last=valid[ref]
        self.measured={keep.index(i):p for i,p in valid.items()}
        self.nodes=dict(enumerate(coordinates))
        self.discovery=False
        stock=set(self.nodes)
        # All planning coordinates are relative to the first seen cube; the
        # wheel controller continues to look at physical boxes on every leg.
        survey=np.array([self.relative(q) for q in self.nodes.values()])
        pairs=plan(survey,self.design,np.zeros(2),self.tip,getattr(self.eye,"plan_clearance",(.71,.65)),getattr(self.eye,"landmark_radius",None),
                   getattr(self.eye,"transit_clearance",None),getattr(self.eye,"assembly_gap",None),getattr(self.eye,"verify_loaded_segments",False))
        # Express each observed-source-to-slot displacement in box axes.
        pairs=[(i,self.nodes[i]+rot(-self.angle)@(slot-survey[i])) for i,slot in pairs]
        if hasattr(self,"log_plan"):
            self.log_plan(survey,pairs,self.nodes)
        print("survey and transfer plan complete",flush=True)
        for k,(src,slot) in enumerate(pairs):
            print("pick",k,src,flush=True)
            src=self.approach_transfer(pairs,k,stock)
            slot=pairs[k][1]
            self.secure()
            self.carrying=True
            self.see(True)
            if self.reference==src and len(self.measured)>1:
                self.reference=next(i for i in self.measured if i!=src);self.last=self.measured[self.reference]
            if self.reference==src:
                raise RuntimeError("no independent reference on lift")
            del self.nodes[src];stock.remove(src);self.measured.pop(src,None)
            for retry in range(4):
                try:
                    slot = self.deliver(pairs, k)
                    break
                except DroppedBox:
                    if retry==3:raise
                    self.recover_box()
            self.stage="release"
            self.eye.turn(0);self.release();self.carrying=False
            self.see(True)
            self.eye.look(0,1.10)
            p=self.grip_zone(.32)
            if p is None:
                self.eye.look(.34,.90);p=self.grip_zone(.38)
            if p is None:raise RuntimeError("release not visible in grasp zone")
            if hasattr(self, "remember_nominal_slot"):
                self.remember_nominal_slot(self.count+k, slot)
            self.nodes[self.count+k]=slot+rot(-self.angle)@(p-self.relative(slot))
            self.measured[self.count+k]=p
            self.placed+=1;self.on_placement()
            print("released",self.placed,flush=True)
            self.eye.look(0,.44)
        self.stage="finished";self.stop()
    def ground(self):
        p=self.grip_zone(.48)
        if p is not None:
            try:return p,face(self.eye,p)
            except RuntimeError:pass
        # Revisit the grasp zone from different directions with the actual head.
        for pan,pitch in ((0,.78),(.32,1.02),(-.32,1.02),(0,1.10)):
            self.eye.look(pan,pitch)
            p=self.grip_zone(.54)
            if p is not None:
                try:return p,face(self.eye,p)
                except RuntimeError:pass
        raise RuntimeError("could not reacquire cube faces in local grasp zone")
    def secure(self):
        self.eye.look(0,1.10)
        p,edge=self.ground()
        origin_angle=self.angle
        self.pivot_node=self.nodes[self.reference]+rot(-self.angle)@(p-self.last)
        start_edge=edge
        for tick in range(42):
            # The observed box stays still until the hands close. Its edges
            # and center give the orientation and offsets of nearby landmarks.
            self.angle+=wrap(origin_angle+edge-start_edge-self.angle)
            self.last=p+rot(self.angle)@(self.nodes[self.reference]-self.pivot_node)
            self.see(tick%4==0)
            if abs(edge)<np.deg2rad(2.0) and np.linalg.norm(p-self.tip+[.025,0])<.033:break
            pivot(self,p,self.tip-[.025,0],edge)
            p,edge=self.ground()
        self.eye.turn(0);self.stop()
        self.lift_centered()
    def restore(self):
        # During the pivot, the hands stay over the visually observed pickup.
        # Their bearing to one fixed neighbor can resolve rotation even if a
        # second neighbor is temporarily hidden behind the robot's arms.
        for tick in range(40):
            self.see(tick%3==0)
            angles=[]
            for i,p in self.measured.items():
                a=self.nodes[i]-self.pivot_node
                b=p-(self.tip-[.025,0])
                if np.linalg.norm(a)<1.0 or abs(np.linalg.norm(a)-np.linalg.norm(b))>.18:continue
                theta=np.arctan2(a[0]*b[1]-a[1]*b[0],a@b)
                if abs(theta-self.angle)<.18:angles.append(theta)
            if angles and len(self.measured)<3:self.angle=.4*self.angle+.6*np.median(angles)
            error=self.angle-self.plan_angle
            if abs(error)<np.deg2rad(1.5):break
            if not angles and len(self.measured)<2:break
            pivot(self,self.tip,self.tip,error,loaded_restore=True)
        self.eye.turn(0);self.stop()
    def go(self,target,stage,*args,**kwargs):
        if stage=="approach stock box" and not hasattr(self,'plan_angle'):self.plan_angle=self.angle
        self.release=self.eye.release
        if stage=="place relative to neighbor":
            self.restore()
            drive=self.drive
            def bounded(velocity,seconds):
                velocity=np.asarray(velocity,dtype=float)
                speed=np.linalg.norm(velocity)
                drive(velocity*min(1.,.23/max(.001,speed)),seconds)
            self.drive=bounded
            try:self.navigate(target,stage,*args,**kwargs)
            finally:self.drive=drive
            self.slot=target-np.array([.020,0])
            self.release=self.checked_release
        else:self.navigate(target,stage,*args,**kwargs)
    def checked_release(self):
        self.release=self.eye.release
        for attempt in range(9):
            # Compensate a small residual pickup yaw using visible neighbor bearings.
            self.eye.look(0,.90)
            for tick in range(24):
                self.see(tick%4==0)
                try:observed=face(self.eye,self.tip,raised=True)
                except RuntimeError:break
                error=wrap(self.angle-self.plan_angle-observed)
                delta=self.relative(self.slot)-(self.tip-[.025,0])
                if abs(error)<np.deg2rad(1.4) and np.linalg.norm(delta)<.032:break
                if abs(self.angle-self.plan_angle)>np.deg2rad(22) and abs(error)>np.deg2rad(3):break
                rate=float(np.clip(error,-.13,.13))
                self.eye.turn(rate)
                self.drive(np.clip(delta-rate*np.array([0,self.tip[0]]),-.19,.19),.27)
            self.eye.turn(0);self.stop();self.eye.release();self.eye.look(0,1.10)
            self.see(True)
            p,yaw=self.ground()
            err=abs(np.rad2deg(wrap(yaw-self.angle+self.plan_angle)))
            dist=np.linalg.norm(p-self.relative(self.slot))
            print(f"inspect box {self.placed+1} attempt {attempt+1} angle {err:.2f} deg offset {dist:.3f} m",flush=True)
            if err<=3.8 and dist<=.075: return
            if attempt<8:
                self.stage="regrasp and replace"
                self.secure()
                self.restore()
                self.stage="release"
        raise RuntimeError("box still outside visual placement tolerance after 9 releases")
