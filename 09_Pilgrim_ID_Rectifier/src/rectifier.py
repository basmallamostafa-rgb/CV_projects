"""Pilgrim ID & Luggage-Tag Rectifier.
Classical CV pipeline: quadrilateral detection -> homography -> white balance -> CLAHE.
"""
from pathlib import Path
import cv2
import numpy as np

def order_points(pts):
    pts=np.asarray(pts,dtype=np.float32).reshape(4,2)
    s=pts.sum(axis=1); d=np.diff(pts,axis=1).reshape(-1)
    return np.array([pts[np.argmin(s)],pts[np.argmin(d)],pts[np.argmax(s)],pts[np.argmax(d)]],dtype=np.float32)

def detect_document_corners(image):
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    edges=cv2.Canny(blur,45,150)
    edges=cv2.dilate(edges,np.ones((3,3),np.uint8),iterations=1)
    contours,_=cv2.findContours(edges,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    candidates=sorted(contours,key=cv2.contourArea,reverse=True)
    image_area=image.shape[0]*image.shape[1]
    for contour in candidates[:20]:
        if cv2.contourArea(contour)<0.12*image_area: continue
        peri=cv2.arcLength(contour,True)
        approx=cv2.approxPolyDP(contour,0.02*peri,True)
        if len(approx)==4 and cv2.isContourConvex(approx):
            return order_points(approx.reshape(4,2))
    raise RuntimeError('Document boundary not found. Use a clearer image with all four edges visible.')

def rectify_document(image, corners=None):
    pts=detect_document_corners(image) if corners is None else order_points(corners)
    tl,tr,br,bl=pts
    widthA=np.linalg.norm(br-bl); widthB=np.linalg.norm(tr-tl)
    heightA=np.linalg.norm(tr-br); heightB=np.linalg.norm(tl-bl)
    width=max(1,int(max(widthA,widthB))); height=max(1,int(max(heightA,heightB)))
    dst=np.array([[0,0],[width-1,0],[width-1,height-1],[0,height-1]],dtype=np.float32)
    H=cv2.getPerspectiveTransform(pts,dst)
    return cv2.warpPerspective(image,H,(width,height)),pts,H

def gray_world_white_balance(image):
    # My Improvements: gray-world channel balancing corrects outdoor color casts before local contrast enhancement.
    f=image.astype(np.float32)
    means=f.reshape(-1,3).mean(axis=0)
    target=float(means.mean())
    gains=target/(means+1e-6)
    balanced=np.clip(f*gains.reshape(1,1,3),0,255).astype(np.uint8)
    return balanced,gains.tolist()

def enhance_local_contrast(image, clip_limit=2.5, tile_grid=(8,8)):
    lab=cv2.cvtColor(image,cv2.COLOR_BGR2LAB)
    l,a,b=cv2.split(lab)
    clahe=cv2.createCLAHE(clipLimit=float(clip_limit),tileGridSize=tile_grid)
    out=cv2.merge([clahe.apply(l),a,b])
    return cv2.cvtColor(out,cv2.COLOR_LAB2BGR)

def process_image(image, clip_limit=2.5):
    rectified,corners,H=rectify_document(image)
    balanced,gains=gray_world_white_balance(rectified)
    enhanced=enhance_local_contrast(balanced,clip_limit=clip_limit)
    return {'rectified':rectified,'balanced':balanced,'enhanced':enhanced,'corners':corners.tolist(),'homography':H.tolist(),'white_balance_gains':gains}

def compare_clahe(image, clip_limits=(1.5,2.5,4.0)):
    rows=[]
    for limit in clip_limits:
        out=enhance_local_contrast(image,clip_limit=limit)
        gray=cv2.cvtColor(out,cv2.COLOR_BGR2GRAY)
        # Contrast proxy: standard deviation of local luminance; not an OCR accuracy score.
        rows.append({'clip_limit':float(limit),'gray_std':round(float(gray.std()),3)})
    return rows
