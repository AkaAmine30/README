import cv2,numpy as np,sys
out,cols=sys.argv[1],int(sys.argv[2]); fs=sys.argv[3:]
im=[cv2.imread(f) for f in fs]
h,w=im[0].shape[:2]
while len(im)%cols: im.append(np.zeros_like(im[0]))
rows=[np.hstack(im[i:i+cols]) for i in range(0,len(im),cols)]
cv2.imwrite(out,np.vstack(rows))
