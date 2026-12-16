import argparse, json
from pathlib import Path
import cv2
from src.rectifier import process_image, compare_clahe
ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description='Rectify and enhance an ID/tag photo')
    p.add_argument('--input',default='data/samples/sample_harsh_lighting.jpg')
    p.add_argument('--experiments',action='store_true')
    args=p.parse_args()
    image=cv2.imread(str(ROOT/args.input))
    if image is None: raise FileNotFoundError(f'Cannot read input image: {args.input}')
    result=process_image(image)
    out=ROOT/'output'; out.mkdir(exist_ok=True)
    for name in ('rectified','balanced','enhanced'):
        cv2.imwrite(str(out/f'{name}.jpg'),result[name])
    report={'input':args.input,'detected_corners':result['corners'],'white_balance_gains':result['white_balance_gains'],'output_size':list(result['enhanced'].shape[1::-1])}
    if args.experiments:
        report['clahe_experiment']=compare_clahe(result['balanced'])
        (out/'clahe_experiment.json').write_text(json.dumps(report['clahe_experiment'],indent=2))
    (out/'run_report.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))
    print('Saved rectified.jpg, balanced.jpg, enhanced.jpg and run_report.json in output/.')
if __name__=='__main__': main()
