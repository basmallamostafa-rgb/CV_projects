import cv2, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def score(frame):
    # Demonstration heuristic: blur + local edge density; not a forensic detector.
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    sharp=cv2.Laplacian(gray,cv2.CV_64F).var()
    edges=cv2.Canny(gray,60,150).mean()
    return float(sharp),float(edges)
def run_demo():
    cap=cv2.VideoCapture(str(ROOT/'data/demo_video.mp4')); out=ROOT/'output'; out.mkdir(exist_ok=True)
    writer=cv2.VideoWriter(str(out/'annotated_video.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),10,(320,240))
    rows=[]; idx=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        sharp,edge=score(frame); label='FAKE-LIKE' if sharp<35 else 'REAL-LIKE'
        cv2.putText(frame,f'{label} sharp={sharp:.1f}',(8,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,255) if label.startswith('FAKE') else (0,220,0),2)
        writer.write(frame); rows.append({'frame':idx,'label':label,'laplacian_variance':sharp,'edge_density':edge}); idx+=1
    cap.release(); writer.release()
    fake=sum(r['label']=='FAKE-LIKE' for r in rows); total=len(rows)
    report={'frames':total,'fake_like_frames':fake,'video_level_vote':'FAKE-LIKE' if fake>total/2 else 'REAL-LIKE','method':'blur/edge heuristic','warning':'Synthetic demonstration only; not a validated deepfake detector.'}
    (out/'frame_scores.json').write_text(json.dumps(rows,indent=2)); (out/'summary.json').write_text(json.dumps(report,indent=2))
    print('Demo complete:',report)
