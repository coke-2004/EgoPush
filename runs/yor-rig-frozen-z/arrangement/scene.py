"""Common random scatter and spawn for assembly tasks."""
import numpy as np
from xml.etree import ElementTree as ET

def xmlvec(values):
    return " ".join(map(str,values))

def scatter(world,seed,count):
    rng=np.random.default_rng(seed)
    center=rng.uniform(-1.5,1.5,2)
    boxes=[]
    for _ in range(100000):
        xy=center+rng.uniform([-2.6,-2.4],[2.6,2.4])
        if all(np.linalg.norm(q-xy)>.80 for q in boxes):boxes.append(xy)
        if len(boxes)==count:break
    else:raise ValueError("too many boxes for the scatter area")
    for i,xy in enumerate(boxes):
        cube=ET.SubElement(world,'body',name=f'b{i}',pos=xmlvec([*xy,.132]),euler=xmlvec([0,0,np.deg2rad(rng.uniform(-180,180))]))
        ET.SubElement(cube,'freejoint')
        ET.SubElement(cube,'geom',name=f'box{i}',type='box',size='.13 .13 .13',mass='.6',rgba='.95 .28 .065 1')
        ET.SubElement(cube,'site',name=f'lid{i}',pos='0 0 .13',size='.001',rgba='0 0 0 0')
    spawn=np.random.default_rng([seed,93013])
    xy=np.array(boxes)
    while True:
        start=xy.mean(0)+spawn.uniform(-3.2,3.2,2)
        if 1.05<np.linalg.norm(xy-start,axis=1).min()<2.2:break
    return start,spawn.uniform(-np.pi,np.pi)
