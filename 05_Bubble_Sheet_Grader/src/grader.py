"""Automated Bubble-Sheet Exam Grader (classical OpenCV)."""
from pathlib import Path
import cv2, numpy as np, json, argparse

ROOT=Path(__file__).resolve().parents[1]
W,H=1000,1400
NQ=20
BUBBLE_CENTERS=[[(270+j*145,330+i*47) for j in range(4)] for i in range(NQ)]


def find_fiducials(gray):
    """Find four dark square corner markers and return their centers in TL,TR,BR,BL order."""
    _,th=cv2.threshold(gray,90,255,cv2.THRESH_BINARY_INV)
    contours,_=cv2.findContours(th,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=[]
    for c in contours:
        area=cv2.contourArea(c)
        if 900 < area < 3500:
            x,y,w,h=cv2.boundingRect(c)
            ratio=w/max(h,1)
            if .78 < ratio < 1.22 and cv2.contourArea(c)/max(w*h,1)>.72:
                candidates.append((x+w/2,y+h/2))
    if len(candidates)<4:
        raise ValueError(f'Expected 4 corner markers; found {len(candidates)}. Check image framing.')
    # Select the four most extreme points, then order by image quadrants.
    pts=np.array(candidates,dtype=np.float32)
    tl=pts[np.argmin(pts[:,0]+pts[:,1])]
    br=pts[np.argmax(pts[:,0]+pts[:,1])]
    tr=pts[np.argmax(pts[:,0]-pts[:,1])]
    bl=pts[np.argmin(pts[:,0]-pts[:,1])]
    return np.array([tl,tr,br,bl],dtype=np.float32)


def rectify_sheet(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image.copy()
    src=find_fiducials(gray)
    dst=np.float32([[55,55],[945,55],[945,1365],[55,1365]])
    Hm=cv2.getPerspectiveTransform(src,dst)
    return cv2.warpPerspective(image,Hm,(W,H),borderValue=(255,255,255))


def quality_check(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    mean=float(np.mean(gray)); std=float(np.std(gray))
    # Broad warning thresholds; not a substitute for a proper scanner-quality metric.
    warnings=[]
    if mean<105: warnings.append('Image may be too dark.')
    if mean>248: warnings.append('Image may be overexposed.')
    if std<25: warnings.append('Image contrast appears too low.')
    return {'mean_brightness':round(mean,2),'contrast_std':round(std,2),'warnings':warnings}


def read_bubbles(rectified, threshold_ratio=.32):
    gray=cv2.cvtColor(rectified,cv2.COLOR_BGR2GRAY) if rectified.ndim==3 else rectified
    # Adaptive threshold handles uneven illumination; ratio is measured inside a smaller
    # central disk so printed bubble outlines do not count as a filled response.
    binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,31,9)
    answers=[]; details=[]
    for qi,row in enumerate(BUBBLE_CENTERS):
        ratios=[]
        for x,y in row:
            mask=np.zeros(gray.shape,np.uint8); cv2.circle(mask,(x,y),9,255,-1)
            vals=binary[mask>0]
            ratios.append(float(np.mean(vals>0)))
        marked=[j for j,r in enumerate(ratios) if r>=threshold_ratio]
        if len(marked)==1: status='answered'; answer='ABCD'[marked[0]]
        elif len(marked)>1: status='multiple_marks'; answer=None
        else: status='blank'; answer=None
        # A low margin between strongest and second strongest is flagged as uncertain.
        ordered=sorted(ratios,reverse=True); margin=ordered[0]-ordered[1]
        if status=='answered' and margin<.12: status='low_confidence'; answer=None
        answers.append(answer)
        details.append({'question':qi+1,'ratios':[round(v,3) for v in ratios], 'marked_options':['ABCD'[j] for j in marked], 'answer':answer,'status':status,'confidence_margin':round(margin,3)})
    return answers,details,binary


def grade_sheet(image_path, answer_key, output_dir, threshold_ratio=.32):
    image=cv2.imread(str(image_path))
    if image is None: raise ValueError(f'Cannot read image: {image_path}')
    q=quality_check(image)
    rect=rectify_sheet(image)
    answers,details,binary=read_bubbles(rect,threshold_ratio)
    key=answer_key['questions']
    correct=wrong=ungraded=0
    for d in details:
        k=str(d['question'])
        if d['status']!='answered': ungraded+=1; d['correct']=None
        else:
            d['correct']=answers[d['question']-1]==key[k]
            if d['correct']: correct+=1
            else: wrong+=1
    total=len(details); score=correct
    annotated=rect.copy()
    for d in details:
        xrow=BUBBLE_CENTERS[d['question']-1]
        color=(0,180,0) if d['correct'] else ((0,140,255) if d['status']!='answered' else (0,0,220))
        for x,y in xrow: cv2.circle(annotated,(x,y),15,color,1)
        cv2.putText(annotated,str(d['question']),(165,xrow[0][1]+5),cv2.FONT_HERSHEY_SIMPLEX,.35,(0,0,0),1)
    output_dir=Path(output_dir); output_dir.mkdir(parents=True,exist_ok=True)
    stem=Path(image_path).stem
    cv2.imwrite(str(output_dir/f'{stem}_rectified.jpg'),rect)
    cv2.imwrite(str(output_dir/f'{stem}_annotated.jpg'),annotated)
    cv2.imwrite(str(output_dir/f'{stem}_threshold.png'),binary)
    result={'student_sheet':Path(image_path).name,'score':score,'total_questions':total,'percentage':round(score/total*100,2),'correct':correct,'wrong':wrong,'ungraded':ungraded,'quality':q,'questions':details}
    (output_dir/f'{stem}_result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result


def item_analysis(results, answer_key):
    analysis={}
    for q in range(1,NQ+1):
        valid=[r['questions'][q-1] for r in results if r['questions'][q-1]['status']=='answered']
        n_correct=sum(1 for d in valid if d['correct'])
        analysis[str(q)]={'valid_responses':len(valid),'correct':n_correct,'facility':round(n_correct/len(valid),3) if valid else None}
    return analysis

# My Improvements:
# 1) Ambiguous and blank responses are not silently graded as wrong; they are flagged for review.
# 2) A confidence-margin check catches weak/uncertain marks instead of forcing a guess.
# 3) Batch grading and item facility analysis turn single-sheet marking into a small exam workflow.
# 4) Image-quality warnings expose dark, washed-out, or low-contrast scans before trusting scores.
# 5) The threshold_ratio parameter is configurable so experiments can measure sensitivity.

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',default='data/test_sheets',help='Image file or folder of sheets')
    ap.add_argument('--threshold',type=float,default=.32)
    ap.add_argument('--experiments',action='store_true')
    args=ap.parse_args()
    key=json.loads((ROOT/'answer_key.json').read_text(encoding='utf-8'))
    src=Path(args.input); src=src if src.is_absolute() else ROOT/src
    files=[src] if src.is_file() else sorted([p for p in src.glob('*') if p.suffix.lower() in {'.jpg','.jpeg','.png'}])
    if not files: raise SystemExit(f'No image files found in {src}')
    out=ROOT/'output'; results=[]
    for f in files:
        try:
            r=grade_sheet(f,key,out,args.threshold); results.append(r)
            print(f"{f.name}: {r['score']}/{r['total_questions']} ({r['percentage']}%), ungraded={r['ungraded']}")
        except Exception as e: print(f'WARNING {f.name}: {e}')
    if results:
        analysis=item_analysis(results,key)
        summary={'sheets_processed':len(results),'mean_score':round(float(np.mean([r['percentage'] for r in results])),2),'item_analysis':analysis}
        (out/'batch_summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
        print(f"\nBatch complete: {len(results)} sheets. Mean score={summary['mean_score']}%")
    if args.experiments:
        exp=[]
        for t in [.22,.27,.32,.37,.42]:
            counts={'answered':0,'multiple_marks':0,'blank':0,'low_confidence':0}
            for f in files:
                im=cv2.imread(str(f))
                try:
                    rect=rectify_sheet(im); _,ds,_=read_bubbles(rect,t)
                    for d in ds: counts[d['status']]+=1
                except Exception: pass
            exp.append({'threshold_ratio':t,**counts})
        (out/'threshold_experiment.json').write_text(json.dumps(exp,indent=2),encoding='utf-8')
        print('Threshold experiment saved to output/threshold_experiment.json')

if __name__=='__main__': main()
