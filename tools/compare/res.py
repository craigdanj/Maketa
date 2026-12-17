# res.py WAV KEY  or  res.py sal|iowa NOTE DYN : between-partial level (per bin) minus partial level (per bin) in bands, 0.5-1.0 s
import sys,numpy as np,soundfile as sf
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmplib import D,KEYS
def bands(p,key,t0=0.5,t1=1.0):
    x,sr=sf.read(p); m=x.mean(1) if x.ndim>1 else x
    on=int(np.argmax(np.abs(m)>np.abs(m).max()*0.1)); m=m[on:]
    n=int((t1-t0)*sr); seg=m[int(t0*sr):int(t0*sr)+n]*np.hanning(n); N=1<<18
    S=np.abs(np.fft.rfft(seg,N))**2; f=np.fft.rfftfreq(N,1/sr); f0=440*2**((key-69)/12)
    B={36:1.1e-4,60:2.8e-4,84:2.2e-3}[key]; mask=np.zeros_like(f,bool)
    for k in range(1,400):
        fn=k*f0*np.sqrt(1+B*k*k)
        if fn>20000: break
        mask|=(f>fn*0.985)&(f<fn*1.015)
    tot=S[mask&(f>50)].sum()
    return [round(10*np.log10(S[(f>=c/1.41)&(f<c*1.41)&~mask].sum()/tot+1e-30)) for c in [300,600,1200,2400,4800]]
if __name__=='__main__':
    a=sys.argv[1:]
    if a[0] in ('sal','iowa'): print(a, bands(f'{D}/{a[0]}_t/{a[1]}-{a[2]}.wav',KEYS[a[1]]))
    else: print(a[0].split('/')[-1], bands(a[0],int(a[1])))
