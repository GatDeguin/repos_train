"""No dependency test for the exact committed crop function; synthetic, not LSA evidence."""
import ast
import math
import random
from pathlib import Path
from types import SimpleNamespace

src=Path(__file__).with_name("t104_probe.py")
tree=ast.parse(src.read_text())
node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="crop_for_pose")
ns={"math":math}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(src),"exec"),ns)
crop=ns["crop_for_pose"]
rng=random.Random(104)
W,H=960,540
ids=(0,11,12,13,14,15,16,19,20,23,24)
def pnt(x,y,v=1):return SimpleNamespace(x=x,y=y,visibility=v)
assert crop(None,W,H)==(0,0,W,H)
assert crop([pnt(.5,.5,0)]*33,W,H)==(0,0,W,H)
assert crop([pnt(.5,.5)]*33,W,H)==(0,0,W,H)
counts={"synthetic_cases":10000,"nonfull_crops":0,"out_of_bounds":0,"known_visible_point_excluded":0,"aspect_error_over_1px":0}
for _ in range(counts["synthetic_cases"]):
    cx,cy=rng.random(),rng.random();span=rng.uniform(.02,.65)
    p=[pnt(max(0,min(1,cx+rng.uniform(-span,span))),max(0,min(1,cy+rng.uniform(-span,span))),rng.uniform(.55,1)) for _ in range(33)]
    x0,y0,x1,y1=crop(p,W,H)
    if not(0<=x0<x1<=W and 0<=y0<y1<=H):counts["out_of_bounds"]+=1
    if (x0,y0,x1,y1)!=(0,0,W,H):counts["nonfull_crops"]+=1
    if any(not(x0-1<=p[i].x*W<=x1+1 and y0-1<=p[i].y*H<=y1+1) for i in ids):counts["known_visible_point_excluded"]+=1
    if abs((x1-x0)-(y1-y0)*W/H)>1.5:counts["aspect_error_over_1px"]+=1
print(counts)
assert not counts["out_of_bounds"] and not counts["known_visible_point_excluded"] and not counts["aspect_error_over_1px"]
