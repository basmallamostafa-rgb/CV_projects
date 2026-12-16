"""Fixed-camera vehicle counting with MOG2, tracking and optional crop classifier."""
from pathlib import Path
import argparse, json, cv2, numpy as np
from collections import defaultdict

VEHICLE_CLASSES=['car','bus','truck','motorcycle']
def process_video(video,out='output/annotated.mp4',line_y=None,min_area=900):
    cap=cv2.VideoCapture(str(video))
    if not cap.isOpened(): raise ValueError(f'Cannot open video: {video}')
    fps=cap.get(cv2.CAP_PROP_FPS) or 25; w=int(cap.get(3)); h=int(cap.get(4)); line_y=line_y or h//2
    Path(out).parent.mkdir(parents=True,exist_ok=True); writer=cv2.VideoWriter(out,cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    bg=cv2.createBackgroundSubtractorMOG2(history=500,varThreshold=32,detectShadows=True)
    kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(5,5)); tracks={}; next_id=0; counted=set(); totals=defaultdict(int); frame_no=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        mask=bg.apply(frame); _,mask=cv2.threshold(mask,220,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,kernel,iterations=1); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,kernel,iterations=2)
        contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE); detections=[]
        for c in contours:
            if cv2.contourArea(c)<min_area: continue
            x,y,bw,bh=cv2.boundingRect(c); detections.append((x+bw//2,y+bh//2,(x,y,bw,bh)))
        # Greedy centroid association: transparent lightweight tracker, suitable for fixed-camera demos.
        used=set(); new_tracks={}
        for cx,cy,box in detections:
            candidates=[(np.hypot(cx-v[0],cy-v[1]),tid,v) for tid,v in tracks.items() if tid not in used]
            if candidates and min(candidates)[0]<55:
                _,tid,old=min(candidates); used.add(tid); prev_y=old[1]
            else: tid=next_id; next_id+=1; prev_y=cy
            new_tracks[tid]=(cx,cy,box)
            x,y,bw,bh=box; cv2.rectangle(frame,(x,y),(x+bw,y+bh),(0,220,0),2); cv2.putText(frame,f'ID {tid}',(x,y-6),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,0),1)
            if (prev_y<line_y<=cy or prev_y>line_y>=cy) and tid not in counted:
                counted.add(tid); totals['vehicle']+=1
        tracks=new_tracks
        cv2.line(frame,(0,line_y),(w,line_y),(0,0,255),2); cv2.putText(frame,f'Count: {totals["vehicle"]}',(20,35),cv2.FONT_HERSHEY_SIMPLEX,1,(255,255,255),2)
        writer.write(frame); frame_no+=1
    cap.release(); writer.release()
    result={'frames_processed':frame_no,'total_line_crossings':totals['vehicle'],'counting_method':'MOG2 + morphology + centroid association','output_video':out}
    Path('output/count_report.json').write_text(json.dumps(result,indent=2)); return result

def main():
    p=argparse.ArgumentParser(); p.add_argument('--video',required=True); p.add_argument('--output',default='output/annotated.mp4'); p.add_argument('--line-y',type=int); p.add_argument('--min-area',type=int,default=900); a=p.parse_args(); print(json.dumps(process_video(a.video,a.output,a.line_y,a.min_area),indent=2))
if __name__=='__main__': main()
