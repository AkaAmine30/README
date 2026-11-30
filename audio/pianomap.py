import soundfile as sf, numpy as np, glob, re, math, json
out={}
for p in sorted(glob.glob('samples/Keys/Upright Piano/*dyn1*.wav')):
    x,sr=sf.read(p,always_2d=True); x=x.mean(1); i=int(np.argmax(np.abs(x)>0.1*np.abs(x).max())); x=x[i+int(.05*sr):i+int(.9*sr)]
    n=len(x); X=np.abs(np.fft.rfft(x*np.hanning(n),8*n)); fr=np.fft.rfftfreq(8*n,1/sr)
    best=(0,0)
    for k in range(21,109):
        f=440*2**((k-69)/12); s=0
        for h in range(1,7):
            fh=f*h*(1+0.00012*h*h)
            if fh>sr/2-200: break
            m=(fr>fh*0.985)&(fr<fh*1.015); s+=np.log1p(X[m].max()/X.max()*50)/h**0.35 if m.any() else 0
            mh=(fr>f*(h-.5)*0.99)&(fr<f*(h-.5)*1.01); s-=0.7*np.log1p(X[mh].max()/X.max()*50)/h**0.35 if mh.any() else 0
        if s>best[0]: best=(s,k)
    idx=re.search(r'_(\d{3})\.wav',p)[1]; out[idx]=best[1]
print(out)
ks=list(out.values()); print(np.diff(ks))
