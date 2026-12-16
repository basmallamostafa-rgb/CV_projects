import cv2, numpy as np, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def run_demo():
    im=cv2.imread(str(ROOT/'data/crowd_sample.jpg')); out=ROOT/'output'; out.mkdir(exist_ok=True)
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); blur=cv2.GaussianBlur(gray,(5,5),0)
    _,mask=cv2.threshold(blur,105,255,cv2.THRESH_BINARY); mask=cv2.morphologyEx(mask,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,cent=cv2.connectedComponentsWithStats(mask,8); valid=[(x,y,w,h,a) for x,y,w,h,a in stats[1:] if 8<=a<=500]
    heat=cv2.applyColorMap(cv2.GaussianBlur(mask,(0,0),15),cv2.COLORMAP_JET); overlay=cv2.addWeighted(im,.55,heat,.45,0)
    for x,y,w,h,a in valid: cv2.circle(overlay,(x+w//2,y+h//2),3,(255,255,255),-1)
    count=len(valid); density=count/(im.shape[0]*im.shape[1]/10000)
    level='SAFE' if density<3 else ('CAUTION' if density<7 else 'OVERCROWDED')
    cv2.putText(overlay,f'Blobs: {count} | {level}',(12,28),cv2.FONT_HERSHEY_SIMPLEX,.7,(255,255,255),2)
    cv2.imwrite(str(out/'01_foreground_mask.png'),mask); cv2.imwrite(str(out/'02_density_heatmap.png'),overlay)
    (out/'density_report.json').write_text(json.dumps({'candidate_blobs':count,'normalized_density':density,'level':level,'method':'threshold + connected components + Gaussian heatmap','warning':'Synthetic elevated-view sample; not a validated safety monitoring system.'},indent=2))
    print('Demo complete:',count,'candidate blobs;',level)
