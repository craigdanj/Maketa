import sys,numpy as np
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmplib import *
R=os.path.join(os.environ.get('PIANO_SAMPLES','samples'),'render2')
def lv(m,sr,t,f0,B,ns,w=8192):
    i=int(t*sr); seg=m[i:i+w]*np.hanning(w); N=1<<16; S=np.abs(np.fft.rfft(seg,N)); f=np.fft.rfftfreq(N,1/sr)
    out=[]
    for n in ns:
        fn=n*f0*np.sqrt(1+B*n*n); sel=(f>fn*0.99)&(f<fn*1.01); out.append(20*np.log10(S[sel].max()+1e-12))
    return np.array(out)
