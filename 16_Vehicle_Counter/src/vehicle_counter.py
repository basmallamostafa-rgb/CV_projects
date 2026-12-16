import cv2, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run_demo():
    cap=cv2.VideoCapture(str(ROOT/'data/junction_sample.mp4')); out=ROOT/'output'; out.mkdir(exist_ok=True)
    w=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); h=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer=cv2.VideoWriter(str(out/'annotated_count.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),15,(w,h))
    bg=cv2.createBackgroundSubtractorMOG2(history=80,varThreshold=32,detectShadows=False)
    line_y=h//2; tracks={}; nextid=0; counted=set(); total=0; frame_no=0
    while True:
        ok,fr=cap.read()
        if not ok: break
        mask=bg.apply(fr); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(3,3))); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(15,7)))
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); centers=[]
        for c in contours:
            x,y,bw,bh=cv2.boundingRect(c)
            if bw*bh<450 or bw>180 or bh>90: continue
            cx=x+bw//2; cy=y+bh//2; centers.append((cx,cy,x,y,bw,bh))
        newtracks={}
        for cx,cy,x,y,bw,bh in centers:
            candidates=[(abs(cx-px)+abs(cy-py),tid,py) for tid,(px,py) in tracks.items() if tid not in newtracks and abs(cx-px)<90 and abs(cy-py)<65]
            if candidates:
                _,tid,oldy=min(candidates)
            else: tid=nextid; nextid+=1; oldy=cy
            newtracks[tid]=(cx,cy)
            if (oldy-line_y)*(cy-line_y)<=0 and oldy!=cy and tid not in counted: counted.add(tid); total+=1
            cv2.rectangle(fr,(x,y),(x+bw,y+bh),(0,220,0),2); cv2.putText(fr,f'ID {tid}',(x,y-5),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1)
        tracks=newtracks; cv2.line(fr,(0,line_y),(w,line_y),(0,0,255),2); cv2.putText(fr,f'Crossing count: {total}',(15,30),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2); writer.write(fr); frame_no+=1
    cap.release(); writer.release()
    (out/'count_report.json').write_text(json.dumps({'frames_processed':frame_no,'line_crossing_count':total,'note':'Synthetic traffic clip; heuristic centroid tracker, not a real Cairo traffic measurement.'},indent=2))
    print('Demo complete. Line crossings:',total)
