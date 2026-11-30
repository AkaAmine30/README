import cv2,numpy as np,glob,sys
d,s,step,out,cols=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4],int(sys.argv[5])
a=int(sys.argv[6]) if len(sys.argv)>6 else 1; b=int(sys.argv[7]) if len(sys.argv)>7 else 999
fs=[f for f in sorted(glob.glob(f'{d}/s{s}_*.png')) if a<=int(f[-8:-4])<=b][::step]
im=[]
for f in fs:
    x=cv2.resize(cv2.imread(f),(1920//cols,int(804/cols))); cv2.putText(x,f[-8:-4],(5,15),0,.45,(255,255,255),1); im.append(x)
while len(im)%cols: im.append(im[0]*0)
cv2.imwrite(out,np.vstack([np.hstack(im[i:i+cols]) for i in range(0,len(im),cols)]))
