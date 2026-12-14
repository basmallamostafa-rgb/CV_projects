import cv2
import numpy as np
from pathlib import Path

class PanoramaStitcher:
    """Feature-based stitching with executable ORB/SIFT and parameter experiments."""
    def __init__(self, method="ORB", ratio=0.75, ransac=5.0, max_features=5000):
        self.method=method.upper(); self.ratio=ratio; self.ransac=ransac
        if self.method=="ORB":
            self.detector=cv2.ORB_create(nfeatures=max_features); norm=cv2.NORM_HAMMING
        elif self.method=="SIFT":
            if not hasattr(cv2,"SIFT_create"): raise RuntimeError("SIFT unavailable in this OpenCV build")
            self.detector=cv2.SIFT_create(nfeatures=max_features); norm=cv2.NORM_L2
        else: raise ValueError("method must be ORB or SIFT")
        self.matcher=cv2.BFMatcher(norm,crossCheck=False)

    def features(self,image):
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        kp,desc=self.detector.detectAndCompute(gray,None)
        if desc is None or len(kp)<4: raise RuntimeError("Not enough features detected")
        return kp,desc

    def estimate_pair(self,reference,moving):
        kr,dr=self.features(reference); km,dm=self.features(moving)
        pairs=self.matcher.knnMatch(dm,dr,k=2)
        # Experiment hook: ratio is configurable (0.70/0.75/0.85 are compared below).
        good=[m for pair in pairs if len(pair)==2 for m,n in [pair] if m.distance<self.ratio*n.distance]
        if len(good)<4: raise RuntimeError(f"Only {len(good)} good matches; increase overlap")
        src=np.float32([km[m.queryIdx].pt for m in good]).reshape(-1,1,2)
        dst=np.float32([kr[m.trainIdx].pt for m in good]).reshape(-1,1,2)
        # RANSAC rejects correspondences that do not fit the same projective transform.
        H,mask=cv2.findHomography(src,dst,cv2.RANSAC,self.ransac)
        if H is None or mask is None: raise RuntimeError("Homography estimation failed")
        inside=int(mask.sum())
        return H,{"method":self.method,"good_matches":len(good),"ransac_inliers":inside,"inlier_ratio":round(inside/len(good),4),"ratio_threshold":self.ratio,"ransac_threshold_px":self.ransac}

    @staticmethod
    def corners(im,H):
        h,w=im.shape[:2]; p=np.float32([[0,0],[w,0],[w,h],[0,h]]).reshape(-1,1,2)
        return cv2.perspectiveTransform(p,H)

    @staticmethod
    def feather_blend(images,masks):
        # Custom improvement: distance-transform weights reduce hard seams in overlaps.
        total=weights_total=None
        for im,mask in zip(images,masks):
            valid=(mask>0).astype(np.uint8); weight=cv2.distanceTransform(valid,cv2.DIST_L2,3).astype(np.float32); weight[valid==0]=0
            if total is None:
                h,w=mask.shape; total=np.zeros((h,w,3),np.float32); weights_total=np.zeros((h,w),np.float32)
            total+=im.astype(np.float32)*weight[:,:,None]; weights_total+=weight
        out=np.zeros_like(total,dtype=np.uint8); valid=weights_total>0
        out[valid]=np.clip(total[valid]/weights_total[valid,None],0,255).astype(np.uint8)
        return out

    def stitch(self,paths):
        if len(paths)<2: raise ValueError("At least two images required")
        images=[]
        for p in paths:
            im=cv2.imread(str(p))
            if im is None: raise FileNotFoundError(p)
            images.append(im)
        transforms=[np.eye(3)]; report=[]
        for i in range(1,len(images)):
            H,metrics=self.estimate_pair(images[i-1],images[i]); transforms.append(transforms[-1]@H)
            metrics["pair"]=f"{Path(paths[i-1]).name} -> {Path(paths[i]).name}"; report.append(metrics)
        pts=np.concatenate([self.corners(im,H) for im,H in zip(images,transforms)])
        lo=np.floor(pts.min(axis=0).ravel()).astype(int); hi=np.ceil(pts.max(axis=0).ravel()).astype(int)
        w,h=(hi-lo).astype(int)
        if w<=0 or h<=0 or w*h>100_000_000: raise RuntimeError("Invalid panorama canvas")
        shift=np.array([[1,0,-lo[0]],[0,1,-lo[1]],[0,0,1]],float); warped=[]; masks=[]
        for im,H in zip(images,transforms):
            M=shift@H; warped.append(cv2.warpPerspective(im,M,(w,h)))
            masks.append(cv2.warpPerspective(np.full(im.shape[:2],255,np.uint8),M,(w,h)))
        pano=self.feather_blend(warped,masks)
        nz=cv2.findNonZero((cv2.cvtColor(pano,cv2.COLOR_BGR2GRAY)>0).astype(np.uint8))
        if nz is not None:
            x,y,cw,ch=cv2.boundingRect(nz); pano=pano[y:y+ch,x:x+cw]
        return pano,report

def get_images(folder):
    p=Path(folder); files=[]
    for ext in ('*.jpg','*.jpeg','*.png','*.webp'): files.extend(p.glob(ext))
    return sorted(files)
