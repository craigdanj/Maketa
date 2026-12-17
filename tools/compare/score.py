# score.py DIR : stock renders DIR/{n}-{d}.wav vs both libs
import sys,numpy as np,statistics as st
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmplib import *
def hf_decay(m,sr,key,t0=0.3,t1=2.5,lo=15,hi=45):
    f0=440*2**((key-69)/12); N=1<<15; out=[]
    def lv(t):
        seg=m[int(t*sr):int(t*sr)+8192]*np.hanning(8192); S=np.abs(np.fft.rfft(seg,N)); f=np.fft.rfftfreq(N,1/sr); return S,f
    S0,f=lv(t0); S1,_=lv(t1)
    for n in range(lo,hi):
        fn=n*f0*np.sqrt(1+1.2e-4*n*n); sel=(f>fn*0.98)&(f<fn*1.02)
        if fn>9000: break
        out.append(20*np.log10(S0[sel].max()+1e-12)-20*np.log10(S1[sel].max()+1e-12))
    return round(float(np.median(out))/(t1-t0),1) if out else None
errs=[]
for lib in ['iowa','sal']:
  for n in NOTES:
    for d in DYNS:
      o,sr=load(f'{D}/{lib}_t/{n}-{d}.wav'); s,_=load(f'{sys.argv[1]}/{n}-{d}.wav')
      L=min(len(o),len(s)); mo,ms=mono(o[:L]),mono(s[:L])
      ns,(lo_,ls),keep=partial_levels(mo,[ms],sr,KEYS[n])
      dd=(ls-lo_)[keep]; dd-=dd.mean(); e=float(np.sqrt((dd**2).mean())); errs.append(e)
      to,eo=env_db(mo,sr); ts,es=env_db(ms,sr)
      line=f"{lib:4} {n}-{d}: err {e:5.1f} | c50 {centroid(mo,sr,0.05):5.0f}/{centroid(ms,sr,0.05):5.0f} c1s {centroid(mo,sr,1.0):5.0f}/{centroid(ms,sr,1.0):5.0f} | d20 {decay_times(to,eo)[0]}/{decay_times(ts,es)[0]}"
      if n=='C2': line+=f" | hfdecay dB/s {hf_decay(mo,sr,36)}/{hf_decay(ms,sr,36)}"
      print(line)
print('median',round(st.median(errs),2))
