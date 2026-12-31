"""Sophia/YOR adapter. Stock swerve modules, arms, grippers and calibrated optics."""
from contextlib import contextmanager
from pathlib import Path
from xml.etree import ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from .perception import centers, projection
from .scene import scatter, xmlvec

ASSETS=Path(__file__).parent/'robots/yor'
CHASSIS_Y=-.20955
SIDES=('left','right')
MODULES=('front_left','back_left','front_right','back_right')
SWEEP={'pan_back_left':2.12,'pan_left':1.08,'pan_front':0.,'pan_right':-1.08,'pan_back_right':-2.12}
TEXTURE=Path(__file__).parent/'robots/rby1/assets/floor_texture.png'


def scene(seed,count,survey=False):
    root=ET.parse(ASSETS/'sophia.mjcf').getroot()
    root.find('compiler').set('meshdir',str(ASSETS/'assets_nero'))
    root.find('option').set('timestep','.002')
    root.find('option').set('noslip_iterations','3')
    root.remove(root.find('keyframe'))
    assets=root.find('asset')
    ET.SubElement(assets,'texture',name='floor_tex',type='2d',file=str(TEXTURE))
    ET.SubElement(assets,'material',name='floor_mat',texture='floor_tex',texrepeat='1 1')
    world=root.find('worldbody')
    ET.SubElement(world,'geom',name='floor',type='plane',size='10.24 10.24 .05',material='floor_mat',condim='4')
    ET.SubElement(world,'light',pos='0 0 4',dir='0 0 -1',directional='true')
    start,yaw=scatter(world,seed,count)
    for i in range(count):world.find(f"body[@name='b{i}']/geom").set('rgba','.8 .26 .18 1')
    base=world.find("body[@name='base']")
    attitude=Rotation.from_euler('z',yaw)*Rotation.from_euler('y',np.pi/2)
    offset=Rotation.from_euler('z',yaw).apply([0,CHASSIS_Y,0])
    base.set('pos',xmlvec([*(start-offset[:2]),.0976221416]))
    del base.attrib['euler']
    base.set('quat',xmlvec(attitude.as_quat(scalar_first=True)))
    if survey in ("fixed_rgbd","bracket_rgbd","dual_height_rgbd","rear_clearance_rgbd","level_rear_rgbd"):
        from .yor_rig import mount_cameras
        mount_cameras(base, native_height=.0976221416, chassis_y=CHASSIS_Y,
                      raised_brackets=(survey != "fixed_rgbd"))
        if survey in ("dual_height_rgbd","rear_clearance_rgbd","level_rear_rgbd"):
            from .yor_rig import mount_low_side_views
            mount_low_side_views(base, .0976221416, CHASSIS_Y, rear=survey in ("rear_clearance_rgbd","level_rear_rgbd"), level_rear=survey == "level_rear_rgbd")
    elif survey:
        # Physical mounts on the pillar, below the shoulders. The CAD base is pitched 90 degrees.
        native=Rotation.from_euler('y',-np.pi/2)
        for name,angle in zip(('front','left','back','right'),np.arange(4)*np.pi/2):
            forward=np.array([np.cos(angle),np.sin(angle),0.])
            right=np.array([np.sin(angle),-np.cos(angle),0.])
            pos=forward*.095+[0,CHASSIS_Y,.79-.0976221416]
            up=forward*np.sin(.43)+[0,0,np.cos(.43)]
            ET.SubElement(base,'camera',name='survey_'+name,pos=xmlvec(native.apply(pos)),
                          xyaxes=xmlvec(np.r_[native.apply(right),native.apply(up)]),fovy='78')
    ET.SubElement(base,'site',name='chassis_imu',quat='.70710678 0 -.70710678 0',size='.001',rgba='0 0 0 0')
    sensors=root.find('sensor')
    if sensors is None:sensors=ET.SubElement(root,'sensor')
    ET.SubElement(sensors,'gyro',name='yaw_rate',site='chassis_imu')
    return ET.tostring(root,encoding='unicode')


class YOR:
    add_survey=False
    replay_title="YOR / 双臂搬运 20 箱"
    replay_cameras=(("ego","头部左目"),("close","头部右目"),("left_wrist","左腕"),("right_wrist","右腕"))
    replay_axes=Rotation.from_euler("y",-np.pi/2).as_matrix()
    replay_y=CHASSIS_Y
    tip=np.array([.45,0.])
    route_clearance=(.39,.43)
    plan_clearance=(.39,.48)
    discovery_cameras=tuple(SWEEP)
    all_cameras=(*SWEEP,'left_wrist','right_wrist')
    grasp_cameras=('ego','left_wrist','right_wrist','close')
    face_cameras=grasp_cameras
    aliases={**dict.fromkeys(SWEEP,'head_zed_left'),'ego':'head_zed_left','close':'head_zed_right',
             'left_wrist':'left_wrist','right_wrist':'right_wrist'}
    def __init__(self,seed,count,width=512,height=320):
        self.width,self.height=width,height
        self.m=m=mj.MjModel.from_xml_string(scene(seed,count,self.add_survey))
        self.d=d=mj.MjData(m)
        self.opt=mj.MjvOption();self.opt.geomgroup[3:]=0
        self.renderer=mj.Renderer(m,height,width);self.frame_hook=None;self.n=0;self.yaw=0.;self.twist=np.zeros(3)
        self.box_addresses=np.array([m.jnt_qposadr[m.body(f'b{i}').jntadr.item()] for i in range(count)])
        self.sensors={key:(m.camera(name).id,) for key,name in self.aliases.items()}
        # Encoder-only forward kinematics in a fixed, level chassis frame.
        self.fk=mj.MjData(m)
        self.fk.qpos[:7]=[0,-CHASSIS_Y,.0976221416,2**-.5,0,2**-.5,0]
        self.enc=m.jnt_qposadr[np.isin(m.jnt_type,[mj.mjtJoint.mjJNT_HINGE,mj.mjtJoint.mjJNT_SLIDE])]
        mj.mj_kinematics(m,self.fk)
        steer=[m.joint(k+'_steer').id for k in MODULES]
        self.offset=self.fk.xanchor[steer,:2].copy()
        self.offset-=self.offset.mean(0)
        self.steer=m.jnt_qposadr[steer]
        self.steering=[m.actuator(k+'_steer_pos').id for k in MODULES]
        self.wheels=[m.actuator('drive_'+k+'_vel').id for k in MODULES]
        self.head=[m.actuator('head_'+k+'_pos').id for k in ('pan','tilt')]
        self.arms=np.array([[m.actuator(f'{s}_arm_joint{i}_pos').id for i in range(1,8)] for s in SIDES])
        self.lift=m.actuator('Lift').id
        with np.load(ASSETS/'grasp.npz') as data:self.opened,self.clamped=data['open'],data['clamp']
        for side in SIDES:
            for finger in "ab":
                joint=f"{side}_gripper_finger_{finger}"
                d.joint(joint).qpos[:]=.045
                d.ctrl[m.actuator(joint+"_pos").id]=.045
        d.ctrl[self.arms]=self.opened;d.ctrl[self.lift]=.12
        d.qpos[m.jnt_qposadr[m.actuator_trnid[self.arms,0]]]=self.opened
        d.joint('lift_joint').qpos[:]=.12;d.joint('sophia_middle_slide').qpos[:]=.06
        self.step(300);self.look(0,.55)

    def step(self,n):
        while n:
            size=min(n,200-self.n%200) if self.frame_hook else n
            mj.mj_step(self.m,self.d,nstep=size);self.n+=size;n-=size
            if self.frame_hook and self.n%200==0:self.frame_hook()

    def stop(self):
        self.brake();self.step(100)

    def turn(self,rate):self.yaw=float(rate)

    def brake(self):
        while np.max(abs(self.twist))>.001:
            self.advance(np.zeros(3),20)
        self.d.ctrl[self.wheels]=0

    def drive(self,v,seconds=.26):
        v=np.asarray(v,float)
        v=v*min(1.,.22/max(np.linalg.norm(v),.001))
        remain=round(seconds/.002)
        while remain:
            k=min(20,remain)
            yaw=np.clip(self.yaw+.45*(self.yaw-self.d.sensor('yaw_rate').data[2]),-.32,.32)
            self.advance(np.r_[v,yaw],k)
            remain-=k

    def advance(self,target_twist,k):
        # Rate-limit both acceleration and braking of the tall, narrow chassis.
        step=k*.002*np.array([.40,.55,.85])
        self.twist+=np.clip(target_twist-self.twist,-step,step)
        x,y,yaw=self.twist
        vx=x-yaw*self.offset[:,1];vy=y+yaw*self.offset[:,0]
        current=self.d.qpos[self.steer];angle=np.arctan2(vy,vx)
        wrap=lambda x:(x+np.pi)%(2*np.pi)-np.pi
        flip=abs(wrap(angle-current))>np.pi/2
        target=wrap(angle+flip*np.pi)
        self.d.ctrl[self.steering]=target
        self.d.ctrl[self.wheels]=np.hypot(vx,vy)*np.where(flip,-1,1)*np.cos(wrap(target-current))/.05077
        self.step(k)

    def look(self,pan,pitch):
        target=np.array([pan,pitch])
        distance=np.max(abs(self.d.ctrl[self.head]-target))
        self.d.ctrl[self.head]=target
        if distance>.015:
            self.brake();self.step(round(100+distance*210))

    @contextmanager
    def scanning(self):
        saved=self.d.ctrl[self.head].copy()
        try:yield
        finally:
            if saved[1]>.70 or saved[1]<0:self.look(*saved)

    def geometry(self,cam):
        self.fk.qpos[self.enc]=self.d.qpos[self.enc]
        mj.mj_kinematics(self.m,self.fk);mj.mj_camlight(self.m,self.fk)
        c=self.sensors[cam][0]
        return self.fk.cam_xpos[c],self.fk.cam_xmat[c].reshape(3,3)

    def observation(self,cam):
        self.renderer.update_scene(self.d,camera=self.aliases[cam],scene_option=self.opt)
        rgb=self.renderer.render()
        self.renderer.enable_depth_rendering()
        try:depth=self.renderer.render()
        finally:self.renderer.disable_depth_rendering()
        fx,fy,cx,cy=projection(self,cam,self.height,self.width)
        y,x=np.ogrid[:self.height,:self.width]
        far=depth**2*(1+((x+.5-cx)/fx)**2+((y+.5-cy)/fy)**2)>4.15**2
        depth[far]=np.inf;rgb[far]=0
        return rgb,depth

    def visible(self,cam,raised=False):
        if cam in SWEEP:self.look(SWEEP[cam],.58)
        if not raised:return centers(self,cam)
        rgb,depth=self.observation(cam);r,g,b=rgb.astype(float).transpose(2,0,1)
        y,x=np.nonzero((r>1.55*g)&(g>1.25*b)&(depth<1.8))
        fx,fy,cx,cy=projection(self,cam,self.height,self.width);z=depth[y,x]
        t,mat=self.geometry(cam)
        pts=np.column_stack(((x+.5-cx)*z/fx,(cy-y-.5)*z/fy,-z))@mat.T+t
        return np.count_nonzero((pts[:,2]>.32)&(np.linalg.norm(pts[:,:2]-self.tip,axis=1)<.25))>=14

    def pose(self,arms,height):
        old=self.d.ctrl[self.arms].copy();start=self.d.ctrl[self.lift]
        for frac in np.linspace(0,1,48):
            self.d.ctrl[self.arms]=old+(arms-old)*frac
            self.d.ctrl[self.lift]=start+(height-start)*frac
            self.step(10)
        self.step(100)

    def grip(self):
        self.stop();self.pose(self.opened,0);self.pose(self.clamped,0);self.pose(self.clamped,.25)
        self.look(0,1.10)
        return any(self.visible(cam,True) for cam in self.grasp_cameras)

    def release(self):
        self.stop();self.pose(self.clamped,.045);self.pose(self.opened,.045);self.pose(self.opened,.12)
        # Withdraw the chassis lip from underneath the released cube before inspection.
        self.turn(0);self.drive([-.12,0],.70);self.stop()


class YORSurvey(YOR):
    """YOR with four supplementary fixed, local pillar cameras for concurrent neighborhood views."""
    add_survey=True
    discovery_cameras=('survey_front','survey_left','survey_back','survey_right')
    all_cameras=(*discovery_cameras,'ego','close','left_wrist','right_wrist')
    aliases={**YOR.aliases,**{name:name for name in discovery_cameras}}
    replay_cameras=(('survey_front','柱前'),('survey_back','柱后'),('survey_left','柱左'),('survey_right','柱右'),
                    *YOR.replay_cameras)

class YORVisualServo(YOR):
    """Stock optics, bimanual box-face servoing, and observed release-error feedback."""
    from .yor_control import YORController as controller_type
    fit_cameras=('ego','left_wrist','right_wrist')
    load_cameras=('right_wrist','left_wrist','close')
    travel_pitch=.58
    track_pairs=True
    landmark_radius=3.15

    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.pose(self.opened,.30)
        self._image_time=-1
        self._images={}

    def release(self):
        # Clear the low chassis rail before spreading the opposed fingertips.
        # The two opening stages let the box settle under gravity and contact.
        self.stop()
        height=.18
        self.pose(self.clamped,height)
        self.pose(self.clamped+.75*(self.opened-self.clamped),height)
        self.step(250)
        self.pose(self.opened,height)
        self.turn(0)
        self.drive([-.12,0],.75)
        self.stop()
        self.pose(self.opened,.30)

    def observation(self,cam):
        # The replay loads arbitrary stored configurations. Cache only during live control.
        if self.frame_hook is None:return super().observation(cam)
        if self._image_time!=self.n:
            self._images.clear()
            self._image_time=self.n
        camera=self.aliases[cam]
        if camera not in self._images:self._images[camera]=super().observation(cam)
        return self._images[camera]


class YORBoundedHead(YORVisualServo):
    """Trial envelope for an installed camera head, pending bench calibration."""
    transit_clearance=YOR.route_clearance
    head_speed=np.deg2rad(60.)
    head_acceleration=np.deg2rad(120.)

    def scan_order(self,names):
        # All sweep aliases use one physical head. Begin at its nearer end
        # instead of rewinding across the full pan range for each new scan.
        sweep=sorted((name for name in names if name in SWEEP),key=SWEEP.get)
        if len(sweep)<2:
            return names
        pan=self.d.joint("head_pan_joint").qpos.item()
        if abs(pan-SWEEP[sweep[-1]])<=abs(pan-SWEEP[sweep[0]]):
            sweep.reverse()
        return [*sweep,*(name for name in names if name not in SWEEP)]

    def look(self,pan,pitch):
        joints=self.m.actuator_trnid[self.head,0]
        target=np.clip([pan,pitch],*self.m.jnt_range[joints].T)
        start=self.d.ctrl[self.head].copy()
        delta=target-start
        distance=np.max(abs(delta))
        if distance<1.e-6:
            return
        self.brake()
        # Cubic smoothstep starts and ends at rest; peaks of its first
        # and second derivatives on the unit interval are 1.5 and 6.
        dt=self.m.opt.timestep
        duration=max(1.5*distance/self.head_speed,np.sqrt(6*distance/self.head_acceleration))
        steps=int(np.ceil(duration/(10*dt)))
        for index in range(1,steps+1):
            t=index/steps
            self.d.ctrl[self.head]=start+delta*t*t*(3-2*t)
            self.step(10)
        for _ in range(50):
            error=target-self.d.qpos[self.m.jnt_qposadr[joints]]
            speed=self.d.qvel[self.m.jnt_dofadr[joints]]
            if np.max(abs(error))<np.deg2rad(2.) and np.max(abs(speed))<np.deg2rad(3.):
                return
            self.step(10)
        raise RuntimeError("head did not settle at observation angle")


class YORLocalView(YORBoundedHead):
    from .yor_control import YORLocalViewController as controller_type


class YORHeadDepth(YORLocalView):
    """Deployment baseline: metric depth is available only at the stereo head."""
    all_cameras=tuple(SWEEP)
    grasp_cameras=("ego","close")
    face_cameras=grasp_cameras
    fit_cameras=grasp_cameras
    load_cameras=grasp_cameras
    tracking_cameras=("ego",)


class YORHandView(YORHeadDepth):
    from .yor_control import YORHandViewController as controller_type


class YORReleaseOffset(YORHandView):
    """Estimate repeatable settling displacement from preceding visual checks."""
    learn_release_offset=True


class YORLidView(YORHeadDepth):
    from .yor_control import YORLidController as controller_type


class YORLidHandView(YORLidView):
    from .yor_control import YORLidHandController as controller_type


class YORLidHandOffset(YORLidHandView):
    learn_release_offset=True


class YORAssemblyClearance(YORLidHandOffset):
    assembly_gap=2*max(YOR.plan_clearance)


class YORRouteRescan(YORAssemblyClearance):
    from .yor_control import YORRouteRescanController as controller_type


class YORCompactRegrasp(YORRouteRescan):
    from .yor_control import YORCompactRegraspController as controller_type

    def grip_for_correction(self):
        # Set the arm span above the cubes, before lowering into the glyph.
        approach = (self.opened + self.clamped) / 2
        self.stop()
        self.pose(approach, .30)
        self.pose(approach, 0)
        self.pose(self.clamped, 0)
        self.pose(self.clamped, .25)
        self.look(0, 1.10)
        return any(self.visible(cam, True) for cam in self.grasp_cameras)


class YORVerifiedTransit(YORCompactRegrasp):
    verify_loaded_segments=True


class YORAdaptiveSweep(YORVerifiedTransit):
    from .yor_control import YORAdaptiveSweepController as controller_type


class YORStockRefresh(YORAdaptiveSweep):
    from .yor_control import YORStockRefreshController as controller_type


class YORVerifiedPickupTransit(YORStockRefresh):
    verify_empty_segments=True
