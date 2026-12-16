"""Classical crowd-density proxy: foreground segmentation, blob count and density heatmap."""
from pathlib import Path
import argparse, json, cv2, numpy as np

def estimate(frame, subtractor=None, min_area=80):
    h,w=frame.shape[:2]
    if subtractor is None:
        # For a single elevated-view image, local texture/edge response is a proxy, not a person detector.
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY); edges=cv2.Canny(gray,45,110)
        mask=cv2.dilate(edges,np.ones((5,5),np.uint8),iterations=1)
    else:
        mask=subtractor.apply(frame); _,mask=cv2.threshold(mask,220,255,cv2.THRESH_BINARY)
        mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8)); mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    n,labels,stats,cent=cv2.connectedComponentsWithStats(mask,8)
    points=[]
    for i in range(1,n):
        x,y,bw,bh,area=stats[i]
        if area>=min_area: points.append((int(cent[i][0]),int(cent[i][1]),int(area)))
    # Smooth spatial activity into a normalized heatmap; this visualizes candidate regions, not exact head counts.
    heat=np.zeros((h,w),np.float32)
    for x,y,area in points: cv2.circle(heat,(x,y),max(8,int(np.sqrt(area))),1.0,-1)
    heat=cv2.GaussianBlur(heat,(0,0),sigmaX=18); heat=heat/(heat.max()+1e-6)
    return {'candidate_blobs':len(points),'activity_density':float(np.mean(heat)),'heatmap':heat,'mask':mask,'points':points}

def image_run(path,outdir='output',min_area=80):
    frame=cv2.imread(str(path))
    if frame is None: raise ValueError(f'Cannot read {path}')
    r=estimate(frame,None,min_area); Path(outdir).mkdir(parents=True,exist_ok=True)
    overlay=frame.copy(); heat_color=cv2.applyColorMap((r['heatmap']*255).astype('uint8'),cv2.COLORMAP_JET); overlay=cv2.addWeighted(frame,.65,heat_color,.35,0)
    for x,y,_ in r['points']: cv2.circle(overlay,(x,y),4,(0,255,255),-1)
    cv2.imwrite(str(Path(outdir)/'density_heatmap.png'),overlay); cv2.imwrite(str(Path(outdir)/'candidate_mask.png'),r['mask'])
    report={'candidate_blobs':r['candidate_blobs'],'activity_density':r['activity_density'],'interpretation':'relative image activity proxy; not a calibrated people count'}
    (Path(outdir)/'density_report.json').write_text(json.dumps(report,indent=2)); return report

def video_run(path,outdir='output',min_area=80):
    cap=cv2.VideoCapture(str(path)); sub=cv2.createBackgroundSubtractorMOG2(history=300,varThreshold=24,detectShadows=True); Path(outdir).mkdir(parents=True,exist_ok=True); rows=[]; idx=0
    while True:
        ok,frame=cap.read()
        if not ok: break
        if idx%5==0:
            r=estimate(frame,sub,min_area); rows.append({'frame':idx,'candidate_blobs':r['candidate_blobs'],'activity_density':r['activity_density']})
        idx+=1
    cap.release(); (Path(outdir)/'density_over_time.json').write_text(json.dumps(rows,indent=2)); return {'frames_processed':idx,'samples':len(rows),'output':str(Path(outdir)/'density_over_time.json')}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--image'); p.add_argument('--video'); p.add_argument('--min-area',type=int,default=80); a=p.parse_args()
    if bool(a.image)==bool(a.video): p.error('Provide exactly one of --image or --video')
    print(json.dumps(image_run(a.image,min_area=a.min_area) if a.image else video_run(a.video,min_area=a.min_area),indent=2))
if __name__=='__main__': main()
