import sys,os,numpy as np,cv2
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import comp as C, final as F
d=sys.argv[1]
for shot,a in ((5,70),(3,9),(6,70)):
    L=[C.load(f'{d}/s{shot}_{a+i:04d}.exr') for i in range(5)]
    S=[F.stabilise(L[i-1],L[i],L[i+1]) for i in (1,2,3)]
    def resid(A,B):
        ea,eb=F.enc(A),F.enc(B); ga,gb=F.gray8(ea),F.gray8(eb)
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM); w,m=F.warp(eb,ga,gb,dis)
        # tonemapped 8bit residual after motion compensation = flicker
        ya=C.agx(A,'AgX - Medium High Contrast'); yb=C.agx(F.dec(w),'AgX - Medium High Contrast')
        r=np.abs(ya-yb).mean(-1)*255
        return r
    r0=resid(L[2],L[1]); r1=resid(S[1],S[0])
    print('shot',shot,'motion-comp residual (8bit levels): raw median %.2f p90 %.2f | stabilised median %.2f p90 %.2f'%(np.median(r0),np.percentile(r0,90),np.median(r1),np.percentile(r1,90)))
    # sharpness preserved?
    lv=lambda x: cv2.Laplacian((C.agx(x,'AgX - Medium High Contrast').mean(-1)*255).astype(np.float32),cv2.CV_32F).std()
    print('    detail (laplacian std) raw %.3f  stabilised %.3f'%(lv(L[2]),lv(S[1])))
