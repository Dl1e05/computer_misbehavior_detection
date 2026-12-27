"""Демо-ролик cam-theft: ролик (2) выровнен по неподвижному фону, края обрезаны, 15 к/с, без звука."""
import sys, subprocess, cv2, numpy as np
src, dst, sheet = sys.argv[1:4]
cap = cv2.VideoCapture(src); fps = cap.get(5)
frames = []; n = 0; nxt = 0.0
while True:
    ok = cap.grab()
    if not ok: break
    if n / fps >= nxt:
        frames.append(cap.retrieve()[1]); nxt += 1/15
    n += 1
h, w = frames[0].shape[:2]
orb, bf = cv2.ORB_create(1500), cv2.BFMatcher(cv2.NORM_HAMMING, True)
P, ref, last, bad = [], None, np.array([1., 0, 0, 0]), 0
mid = len(frames)//2
def feat(im): return orb.detectAndCompute(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None)
ref = feat(frames[mid])                      # к середине: сдвиги меньше, кадр режется меньше
for im in frames:
    k, d = feat(im); m = bf.match(d, ref[1]); good = False
    if len(m) >= 30:
        M, inl = cv2.estimateAffinePartial2D(np.float32([k[x.queryIdx].pt for x in m]), np.float32([ref[0][x.trainIdx].pt for x in m]), ransacReprojThreshold=3)
        if M is not None and inl.sum() >= 25:
            last = np.array([M[0,0], M[1,0], M[0,2], M[1,2]]); good = True
    bad += not good; P.append(last)
P = np.array(P); g = np.exp(-np.arange(-3,4)**2/4.); g /= g.sum()
P = np.stack([np.convolve(np.pad(P[:,i], 3, mode="edge"), g, "valid") for i in range(4)], 1)
Ms = [np.float32([[a,-b,x],[b,a,y]]) for a,b,x,y in P]
ok = np.full((h,w), 255, np.uint8)
for M in Ms: ok = cv2.min(ok, cv2.warpAffine(np.full((h,w),255,np.uint8), M, (w,h)))
I = cv2.integral((ok>250).astype(np.uint8)); best=None
for cw in range(w, 400, -16):
    ch = cw*9//16
    A = I[ch:,cw:]-I[:-ch,cw:]-I[ch:,:-cw]+I[:-ch,:-cw]
    y,x = np.unravel_index(A.argmax(), A.shape)
    if A[y,x] >= cw*ch*0.999: best=(x,y,cw,ch); break
x,y,cw,ch = map(int,best); print("кадров",len(frames),"без опоры",bad,"вырез",best, flush=True)
ff = subprocess.Popen(["ffmpeg","-y","-loglevel","error","-f","rawvideo","-pix_fmt","bgr24","-s","1280x720","-r","15","-i","-","-an","-c:v","libx264","-crf","18","-preset","veryfast","-pix_fmt","yuv420p","-movflags","+faststart",dst], stdin=subprocess.PIPE)
tiles=[]
for i,(im,M) in enumerate(zip(frames,Ms)):
    o = cv2.resize(cv2.warpAffine(im,M,(w,h),flags=cv2.INTER_CUBIC)[y:y+ch,x:x+cw],(1280,720),interpolation=cv2.INTER_CUBIC)
    ff.stdin.write(o.tobytes())
    if i % (len(frames)//11) == 0:
        t=cv2.resize(o,(640,360)); cv2.putText(t,f"{i/15:.0f}s",(8,30),0,1,(0,0,255),2); tiles.append(t)
ff.stdin.close(); ff.wait()
tiles=tiles[:12]; cv2.imwrite(sheet, np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,12,3)]))
