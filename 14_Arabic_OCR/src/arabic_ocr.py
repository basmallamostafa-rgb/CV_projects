import cv2, numpy as np, csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def preprocess(gray):
    blur=cv2.GaussianBlur(gray,(3,3),0)
    return cv2.adaptiveThreshold(blur,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21,9)
def run_demo():
    data=ROOT/'data'; out=ROOT/'output'; out.mkdir(exist_ok=True)
    rows=list(csv.DictReader(open(data/'labels.csv',encoding='utf-8')))
    templates=[]
    for r in rows:
        im=cv2.imread(str(data/r['filename']),0); bw=preprocess(im)
        templates.append((r['label'],cv2.resize(bw,(32,32)).astype('float32')))
    test=cv2.imread(str(data/'char_3.png'),0); bw=preprocess(test)
    # Connected components provide the segmentation stage; largest foreground component is retained.
    n,lab,stats,_=cv2.connectedComponentsWithStats(bw,8)
    comps=[(x,y,w,h,a) for x,y,w,h,a in stats[1:] if a>10]
    comps.sort(key=lambda z:z[0])
    vis=cv2.cvtColor(test,cv2.COLOR_GRAY2BGR)
    for x,y,w,h,a in comps: cv2.rectangle(vis,(x,y),(x+w,y+h),(0,180,0),2)
    sample=cv2.resize(bw,(32,32)).astype('float32')
    scores=[(float(np.mean((sample-t)**2)),label) for label,t in templates]
    scores.sort(); pred=scores[0][1]
    cv2.imwrite(str(out/'01_preprocessed.png'),bw); cv2.imwrite(str(out/'02_segmentation.png'),vis)
    cv2.imwrite(str(out/'03_template_match.png'),cv2.resize(sample,(256,256)))
    (out/'prediction.json').write_text(json.dumps({'predicted_character':pred,'reference_sample':'char_3.png','method':'nearest binary template','distance':scores[0][0],'note':'Tiny synthetic demo only; not a trained OCR model.'},ensure_ascii=False,indent=2),encoding='utf-8')
    print('Demo complete. Predicted character:',pred,'| outputs:',out)
