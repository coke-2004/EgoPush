"""Collision-free wheel waypoints in the current local view."""
import heapq
import numpy as np
from scipy.ndimage import label

def route(goal, obstacles, carrying, tip, clearance=(.55,.49),landmark_radius=None, verify_segments=False, retry_offset_grid=False, _shift_grid=False, grid_step=.13, refine_on_failure=False):
    goal=np.asarray(goal)
    obs=np.asarray(obstacles).reshape(-1,2)
    if not len(obs):return [goal]
    clearance=np.asarray(clearance)
    supported_range=None
    if landmark_radius is not None:
        start_range=np.linalg.norm(obs,axis=1).min()
        goal_range=np.linalg.norm(obs-goal,axis=1).min()
        supported_range=max(landmark_radius,start_range+.02,min(goal_range+.02,3.75))
    for margin,wide in [(m,True) for m in (.075,.045,.02,0.)]+[(m,False) for m in (.05,.015,-.015)]:
        def clear(p):
            gap=np.abs(p[...,None,:]-obs)
            ok=np.all((gap[...,0]>clearance[...,0]+margin)|(gap[...,1]>clearance[...,1]+margin),axis=-1)
            if supported_range is not None:
                # The load is excluded from obs. Keep an independent box in
                # range along the entire detour, including between waypoints.
                ok &= np.min(np.sum(gap*gap,axis=-1),axis=-1)<=supported_range**2
            if carrying:
                gap=np.abs(p[...,None,:]+tip-obs)
                ok &= np.all((gap[...,0]>(.42 if wide else .30)+margin)|(gap[...,1]>(.38 if wide else .30)+margin),axis=-1)
            return ok
        def line(a,b):
            return clear(np.linspace(a,b,max(2,int(np.linalg.norm(b-a)/.055)+1))).all()
        zero=np.zeros(2)
        # A safe straight approach avoids sweeping the outer corner of the
        # grasp across a previously deposited box during a sideways arrival.
        arrival=goal-np.array([.28,0.]) if carrying and wide else goal
        if carrying and not line(arrival,goal):arrival=goal
        if line(zero,arrival):return [arrival,goal] if np.linalg.norm(arrival-goal)>.01 else [goal]
        step=grid_step
        low=np.minimum(zero,goal)-3.6;high=np.maximum(zero,goal)+3.6
        grid_low = low + [step/2, 0.] if _shift_grid else low
        axes=[np.arange(l,h+step,step) for l,h in zip(grid_low,high)]
        coords=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
        valid=clear(coords)
        def closest(p,mask):
            return tuple(np.unravel_index(np.argmin(np.where(mask,np.linalg.norm(coords-p,axis=-1),np.inf)),mask.shape))
        if verify_segments:
            # The gridded path must actually connect to the continuous endpoints.
            # At departure a box may already lie just inside the planning margin.
            # Allow leaving that margin only while no overlap increases.
            def depart(end):
                points=np.linspace(zero,end,max(3,int(np.linalg.norm(end)/.025)+1))
                footprints=[(zero,np.asarray(clearance))]
                if carrying:
                    footprints.append((tip,np.array([.42,.38]) if wide else np.array([.30,.30])))
                for offset,extent in footprints:
                    gap=np.abs(points[:,None,:]+offset-obs)
                    penetration=np.maximum(0,np.min(extent+margin-gap,axis=-1))
                    if np.any(np.diff(penetration,axis=0)>1.e-8):
                        return False
                return supported_range is None or np.all(
                    np.min(np.linalg.norm(points[:,None,:]-obs,axis=2),axis=1)<=supported_range)
            if not valid.any() or not clear(arrival):continue
        start=closest(zero,valid)
        if verify_segments and (np.linalg.norm(coords[start])>.25 or not depart(coords[start])):continue
        groups,_=label(valid)
        end=closest(arrival,groups==groups[start])
        if np.linalg.norm(coords[end]-arrival)>(.13 if wide else .17):continue
        if verify_segments and not line(coords[end],arrival):continue
        previous={start:None};costs={start:0.};queue=[(0.,start)]
        while queue:
            _,u=heapq.heappop(queue)
            if u==end:break
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(-1,1),(1,-1),(-1,-1)):
                v=(u[0]+dx,u[1]+dy)
                if not(0<=v[0]<valid.shape[0] and 0<=v[1]<valid.shape[1]) or not valid[v]:continue
                if dx and dy and not(valid[u[0],v[1]] and valid[v[0],u[1]]):continue
                cost=costs[u]+(1.414214 if dx and dy else 1.)
                if cost>=costs.get(v,np.inf):continue
                costs[v]=cost;previous[v]=u
                heapq.heappush(queue,(cost+np.hypot(v[0]-end[0],v[1]-end[1]),v))
        if end not in previous:continue
        path=[];u=end
        while u is not None:
            path.append(coords[u]);u=previous[u]
        dense=path[::-1]+[arrival]
        corners=[];position=zero
        while dense:
            for j in range(len(dense)-1,-1,-1):
                if line(position,dense[j]):break
            else:
                if verify_segments and (corners or not depart(dense[0])):break
                j=0
            position=dense[j]
            if np.linalg.norm(position-(corners[-1] if corners else zero))>.025:corners.append(position)
            dense=dense[j+1:]
        if dense:continue
        if np.linalg.norm(arrival-goal)>.01:corners.append(goal)
        return corners or [goal]
    if retry_offset_grid and verify_segments and not carrying:
        try:
            return route(goal, obs, carrying, tip, clearance, landmark_radius,
                         verify_segments=True, _shift_grid=True, grid_step=grid_step)
        except RuntimeError:
            if not refine_on_failure:
                raise
        refined = route(goal, obs, carrying, tip, clearance, landmark_radius,
                        verify_segments=True, retry_offset_grid=True, grid_step=grid_step/2)
        print("verified finer pickup route after rescan", flush=True)
        return refined
    raise RuntimeError("observed obstacles block destination stance")
