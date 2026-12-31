"""Fit a known-size cube to simultaneous hand-area RGB-D surface observations."""
import numpy as np
from .perception import projection
from scipy.spatial.transform import Rotation
from scipy.optimize import least_squares

def local_box(world,seed, raised=False, neighbors=(), cameras=None):
    clouds=[];normals=[]
    for cam in (world.fit_cameras if cameras is None else cameras):
        rgb,depth=world.observation(cam); t,r=world.geometry(cam)
        R,G,B=rgb.astype(np.float32).transpose(2,0,1)
        mask=(R>1.55*G)&(G>1.25*B)&(depth<1.5)
        fx,fy,cx,cy=projection(world,cam,*depth.shape)
        y,x=np.nonzero(mask[:-1,:-1]&mask[1:,:-1]&mask[:-1,1:])
        if not len(y):continue
        def points(v,u):
            d=depth[v,u]
            return np.column_stack(((u+.5-cx)*d/fx,(cy-v-.5)*d/fy,-d))@r.T+t
        p=points(y,x); n=np.cross(points(y+1,x)-p,points(y,x+1)-p)
        n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1.e-12)
        n*=np.where(np.sum(n*(t-p),axis=1)>0,1,-1)[:,None]
        good=(np.linalg.norm(p[:,:2]-seed,axis=1)<.32)&(p[:,2]>(.24 if raised else .025))&(p[:,2]<(.58 if raised else .39))
        # Points on a previously identified neighboring cube must not extend the
        # apparent width of the cube in hand. Use the current box-relative
        # predictions only when the neighboring center is clearly distinct.
        for other in neighbors:
            if .22<np.linalg.norm(other-seed)<.62:
                good &= np.linalg.norm(p[:,:2]-other,axis=1)>.18
        p,n=p[good],n[good]
        if len(p)<20:continue
        pick=np.linspace(0,len(p)-1,min(180,len(p)),dtype=int)
        clouds.extend(p[pick]);normals.extend(n[pick])
    if not clouds:return
    p=np.array(clouds);n=np.array(normals)
    # Opposite sides give the same box axis after folding the measured side normals by 90 degrees.
    side=abs(n[:,2])<.48
    if sum(side)<12:return
    yaw=np.angle(np.mean(np.exp(4j*np.arctan2(n[side,1],n[side,0]))))/4
    def err(v):
        axes=Rotation.from_euler('xyz',v[3:]).as_matrix();norm=n@axes
        j=abs(norm).argmax(axis=1);i=np.arange(len(j))
        local=(p-v[:3])@axes
        return np.r_[local[i,j]-.13*np.sign(norm[i,j]),np.maximum(abs(local)-.13,0).ravel(),
                     (.12*(norm-np.eye(3)[j]*np.sign(norm[i,j])[:,None])).ravel()]
    init=[*seed,.36 if raised else .14,0.,0.,yaw]
    res=least_squares(err,init,loss='soft_l1',f_scale=.004,max_nfev=36)
    v=res.x
    e=err(v)[:len(p)]
    if np.mean(abs(e)<.014)<.65 or np.linalg.norm(v[:2]-seed)>.30:return
    return v


def grounded_lid(world,seed, cameras=None):
    """Recover square axes from a visible level lid when side faces are hidden."""
    from scipy.ndimage import label
    from scipy.spatial import ConvexHull, QhullError
    candidates=[]
    for cam in (world.fit_cameras if cameras is None else cameras):
        rgb,depth=world.observation(cam)
        red,green,blue=rgb.astype(float).transpose(2,0,1)
        y,x=np.nonzero((red>1.55*green)&(green>1.25*blue)&(depth<1.5))
        if not len(y):continue
        t,r=world.geometry(cam);fx,fy,cx,cy=projection(world,cam,*depth.shape)
        d=depth[y,x]
        xyz=np.column_stack(((x+.5-cx)*d/fx,(cy-y-.5)*d/fy,-d))@r.T+t
        near=(abs(xyz[:,2]-.26)<.009)&(np.linalg.norm(xyz[:,:2]-seed,axis=1)<.52)
        mask=np.zeros(depth.shape,bool);mask[y[near],x[near]]=True
        labels,count=label(mask)
        groups=labels[y,x]
        for group in range(1,count+1):
            xy=xyz[groups==group,:2]
            if len(xy)<40:continue
            try:hull=ConvexHull(xy)
            except QhullError:continue
            if hull.volume<.26**2*.65:continue
            boundary=xy[hull.vertices]
            edges=np.roll(boundary,-1,axis=0)-boundary
            angles=np.arctan2(edges[:,1],edges[:,0])
            c,s=np.cos(angles),np.sin(angles)
            axes=np.stack((c,-s,s,c),axis=1).reshape(-1,2,2)
            projected=boundary@axes
            spans=np.ptp(projected,axis=1)
            j=np.argmin(spans.prod(axis=1))
            if np.max(abs(spans[j]-.26))>.022:continue
            center=(projected[j].min(0)+projected[j].max(0))*.5@axes[j].T
            candidates.append((np.linalg.norm(center-seed),center,angles[j]))
    if candidates:
        _,center,angle=min(candidates,key=lambda item:item[0])
        return np.r_[center,.13,0.,0.,angle]
