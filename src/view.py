import sys,os,cv2,numpy as np
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import comp as C
out,cols=sys.argv[1],int(sys.argv[2]); im=[]
for p in sys.argv[3:]:
    y=C.grain(C.grade(C.load(p),int(os.path.basename(p)[1])),int(p[-8:-4])); im.append((y[...,::-1]*255+.5).astype(np.uint8))
while len(im)%cols: im.append(im[0]*0)
g=np.vstack([np.hstack(im[i:i+cols]) for i in range(0,len(im),cols)])
cv2.imwrite(out,g,[cv2.IMWRITE_JPEG_QUALITY,92])
