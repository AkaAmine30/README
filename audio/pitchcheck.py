import soundfile as sf, numpy as np, re, glob, os, math
NN={'C':0,'C#':1,'D':2,'D#':3,'E':4,'F':5,'F#':6,'G':7,'G#':8,'A':9,'A#':10,'B':11}
def f0(x,sr):
    x=x[int(.6*sr):int(1.2*sr)]
    if len(x)<sr*.2: return 0
    x=x-x.mean(); n=len(x); X=np.fft.rfft(x*np.hanning(n),4*n); ac=np.fft.irfft(abs(X)**2)[:n]
    ac/=ac[0]; lo=int(sr/2500); hi=int(sr/28)
    seg=ac[lo:hi]; m=seg.max(); 
    pk=[i for i in range(1,len(seg)-1) if seg[i]>seg[i-1] and seg[i]>=seg[i+1] and seg[i]>.88*m]
    return sr/(pk[0]+lo) if pk else 0
for d in ['Strings/Violin Section/susVib','Strings/Violin Section/Trem','Strings/Viola Section/susvib','Strings/Cello Section/susvib','Strings/Cello Section/trem','Strings/Solo Contrabass/SusVib','Strings/Harp','Woodwinds/Flute/susvib','Woodwinds/Oboe/Vib','Brass/F Horn/sus','Percussion/Glock']:
    off=[]; 
    for p in sorted(glob.glob('samples/'+d+'/*.wav'))[:8]:
        m=re.search(r'_([A-G]#?)(\d)(_|\.)',os.path.basename(p)); x,sr=sf.read(p); x=x.mean(1) if x.ndim>1 else x
        f=f0(x,sr); 
        if f: off.append(round(69+12*math.log2(f/440)-((int(m[2])+1)*12+NN[m[1]]),1))
    print(d,'sr',sr,'dur %.1f'%(len(x)/sr),'offsets',off)
