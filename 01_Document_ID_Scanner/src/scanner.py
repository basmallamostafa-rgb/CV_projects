from pathlib import Path
import cv2
import numpy as np

def order_points(points):
    rect=np.zeros((4,2),dtype="float32")
    s=points.sum(axis=1); d=np.diff(points,axis=1).reshape(-1)
    rect[0]=points[np.argmin(s)]; rect[2]=points[np.argmax(s)]
    rect[1]=points[np.argmin(d)]; rect[3]=points[np.argmax(d)]
    return rect

def four_point_transform(image, points):
    rect=order_points(points.astype("float32"))
    tl,tr,br,bl=rect
    w=int(max(np.linalg.norm(br-bl),np.linalg.norm(tr-tl)))
    h=int(max(np.linalg.norm(tr-br),np.linalg.norm(tl-bl)))
    if w<2 or h<2: raise ValueError("Invalid document corners")
    dst=np.array([[0,0],[w-1,0],[w-1,h-1],[0,h-1]],dtype="float32")
    return cv2.warpPerspective(image,cv2.getPerspectiveTransform(rect,dst),(w,h))

def scan_document(image):
    h,w=image.shape[:2]; scale=700.0/max(h,w)
    small=cv2.resize(image,(int(w*scale),int(h*scale)))
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    edges=cv2.Canny(cv2.GaussianBlur(gray,(5,5),0),60,180)
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    corners=None
    for c in sorted(contours,key=cv2.contourArea,reverse=True)[:15]:
        peri=cv2.arcLength(c,True); approx=cv2.approxPolyDP(c,.02*peri,True)
        if len(approx)==4 and cv2.contourArea(approx)>.08*small.shape[0]*small.shape[1]:
            corners=approx.reshape(4,2).astype("float32")/scale; break
    if corners is None:
        raise RuntimeError("Document not found. Show all four corners against a contrasting background.")
    warped=four_point_transform(image,corners)
    gray_w=cv2.cvtColor(warped,cv2.COLOR_BGR2GRAY)
    scanned=cv2.adaptiveThreshold(cv2.GaussianBlur(gray_w,(5,5),0),255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,21,10)
    preview=image.copy(); cv2.polylines(preview,[corners.astype("int32")],True,(0,220,0),4)
    return {"edges":edges,"detected_corners":preview,
            "perspective_corrected":warped,"scanned":scanned}

def save_results(results, folder="results"):
    out=Path(folder); out.mkdir(parents=True,exist_ok=True)
    for name,img in results.items(): cv2.imwrite(str(out/f"{name}.png"),img)
    return out
