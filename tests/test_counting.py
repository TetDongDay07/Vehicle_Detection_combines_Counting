import sys, os, random, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np, cv2
from collections import Counter, defaultdict
from src.counting import *

# 1. chọn lớp theo tên
assert sorted(select_classes({1:'bicycle',2:'car',3:'motorcycle',5:'bus',7:'truck',0:'person'})) == [1,2,3,5,7]
assert select_classes({0:'motorcycle',1:'car',2:'bus',3:'truck',4:'bicycle'}) == [0,1,2,3,4]
assert select_classes(['a'], [3]) == [3]

# 2. so với logic gốc (inline) trên track ngẫu nhiên
def orig(A, B, frames, mh):
    A, B = np.array(A, float), np.array(B, float)
    side = lambda p: np.sign((B[0]-A[0])*(p[1]-A[1])-(B[1]-A[1])*(p[0]-A[0]))
    along = lambda p: np.dot(p-A, B-A)/np.dot(B-A, B-A)
    hits, votes, last, counted, ev = Counter(), defaultdict(Counter), {}, set(), []
    for t, tr in frames:
        for tid, cx, cy, c in tr:
            p = np.array([cx, cy]); hits[tid]+=1; votes[tid][c]+=1; s = side(p)
            if tid in last and s!=0 and s!=last[tid] and tid not in counted and 0<=along(p)<=1 and hits[tid]>=mh:
                ev.append((round(t,2), tid, votes[tid].most_common(1)[0][0], 'down' if s>0 else 'up')); counted.add(tid)
            if s!=0: last[tid]=s
    return ev
random.seed(0)
for trial in range(200):
    frames=[]
    for k in range(60):
        frames.append((k*.066, [(i, random.uniform(0,640), random.uniform(0,360), random.randint(0,4)) for i in range(8) if random.random()<.8]))
    A,B=(50,180),(600,200)
    c=LineCrossCounter(A,B,5); got=[]
    for t,tr in frames: got += [(e['time'],e['track_id'],e['class_id'],e['direction']) for e in c.update(t,tr)]
    assert got==orig(A,B,frames,5), trial
print('parity OK')

# 3. process_video với model giả
d = tempfile.mkdtemp(); vid = f'{d}/v.mp4'
w = cv2.VideoWriter(vid, cv2.VideoWriter_fourcc(*'mp4v'), 30, (320,240))
for _ in range(60): w.write(np.zeros((240,320,3),np.uint8))
w.release()
class T:
    def __init__(s,a): s.a=a
    def cpu(s): return s
    def numpy(s): return np.array(s.a)
    def int(s): return s
    def tolist(s): return list(s.a)
class R:
    def __init__(s,k):
        s.orig_img=np.zeros((240,320,3),np.uint8)
        y=20+k*7   # xe đi từ trên xuống, cắt vạch y=0.5*240=120
        class Bx: pass
        b=Bx(); b.id=T([1]); b.xywh=T([[160,y,30,20]]); b.cls=T([0]); s.boxes=b
class FakeModel:
    names={0:'motorcycle',1:'car'}; predictor='old'
    def track(s, **kw):
        assert kw['classes']==[0,1] and kw['agnostic_nms'] and kw['persist']
        assert s.predictor is None
        for k in range(30): yield R(k)
m=FakeModel(); prog=[]
df,out=process_video(vid,(0,.5,1,.5),model=m,cfg=CountConfig(),out_path=f'{d}/o.mp4',progress_cb=prog.append)
print(df); assert len(df)==1 and df.iloc[0]['class']=='motorcycle' and df.iloc[0]['direction']=='down'
assert prog[-1]==1.0 and os.path.getsize(out)>0
h=reencode_h264(out); print(h, os.path.getsize(h))
c=cv2.VideoCapture(h); assert c.isOpened() and int(c.get(7))>0
df2,_=process_video(vid,(0,.5,1,.5),model=m,cfg=CountConfig())  # dùng lại model, không out
assert len(df2)==1
print('ALL OK')