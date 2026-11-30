import numpy as np, soundfile as sf, cv2
from scipy.signal import stft, butter, sosfilt
import score as S
x,sr=sf.read('mix.wav'); 
print('dur %.2f peak %.2f dBFS  clipped samples %d  DC %.6f'%(len(x)/sr,20*np.log10(np.abs(x).max()),(np.abs(x)>=0.999).sum(),x.mean()))
# inter-sample peak
from scipy.signal import resample_poly
print('true peak %.2f dBTP'%(20*np.log10(np.abs(resample_poly(x,4,1,axis=0)).max())))
# clicks: impulsive energy >12k relative to neighbourhood
for nm in ['mix']+['stem_'+k for k in ('music','wind','fx','voice','heart')]:
    y,_=sf.read(nm+'.wav'); m=y.mean(1)
    h=sosfilt(butter(4,14000,'high',fs=sr,output='sos'),m)
    e=np.abs(h); w=48*10; loc=np.sqrt(np.convolve(h**2,np.ones(w)/w,'same'))+1e-5
    r=e/loc; i=np.nonzero((r>9.5)&(e>0.004))[0]
    t=sorted(set(np.round(i/sr,2))); print('  %-11s suspicious transients: %s'%(nm,t[:15]))
# L/R balance & mono compat
L,R=x[:,0],x[:,1]; print('L/R rms diff %.2f dB  correlation %.2f'%(20*np.log10(L.std()/R.std()),np.corrcoef(L,R)[0,1]))
f,t,Z=stft(x.mean(1),sr,nperseg=4096,noverlap=3072)
D=20*np.log10(np.abs(Z)+1e-6); fr=np.geomspace(40,16000,360)
img=np.stack([np.interp(fr,f,D[:,i]) for i in range(D.shape[1])],1)[::-1]
img=np.clip((img+105)/75,0,1); img=cv2.resize((img*255).astype(np.uint8),(1800,520)); img=cv2.applyColorMap(img,cv2.COLORMAP_INFERNO)
for nm,tt in [('enter',S.t_enter),('IMPACT',S.t_hit),('S2',S.t_s2),('S3',S.t_s3),('S4',S.t_s4),('sit',S.T(4,50)),('S5 dark',S.t_s5),('star out',S.t_out),('BOOP',S.t_boop),('joy',S.t_joy),('S6',S.t_s6),('snug',S.t_snug)]:
    X=int(tt/S.DUR*1800); cv2.line(img,(X,0),(X,520),(255,255,255),1); cv2.putText(img,nm,(X+3,14+(hash(nm)%4)*14),0,.42,(255,255,255),1)
import os; os.makedirs('../lookdev/sheets',exist_ok=True)
cv2.imwrite('../lookdev/sheets/spec.png',img)
