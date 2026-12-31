import mujoco as mj,numpy as np
from arrangement.yor import scene,ASSETS,SIDES
m=mj.MjModel.from_xml_string(scene(1,20,False));d=mj.MjData(m)
d.qpos[:7]=[0,.20955,.09762,2**-.5,0,2**-.5,0]
z=np.load(ASSETS/'grasp.npz')
for f in [0,.25,.4,.5,.6,.7,.8,1]:
 for i,s in enumerate(SIDES):
  for j,v in enumerate(z['clamp'][i]+f*(z['open'][i]-z['clamp'][i])):d.joint(f'{s}_arm_joint{j+1}').qpos[:]=v
  for ab in 'ab':d.joint(f'{s}_gripper_finger_{ab}').qpos[:]=.045
 mj.mj_forward(m,d);yy=[]
 for s in SIDES:
  ys=[]
  for ab in 'ab':
   g=m.geom(f'{s}_finger_{ab}_collision').id;h=m.geom_dataid[g];v=m.mesh_vert[m.mesh_vertadr[h]:m.mesh_vertadr[h]+m.mesh_vertnum[h]]@d.geom_xmat[g].reshape(3,3).T+d.geom_xpos[g];ys.extend(v[:,1])
  yy.append((min(ys),max(ys)))
 print(f, np.round(yy,3))
