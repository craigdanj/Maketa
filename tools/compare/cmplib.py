import numpy as np, soundfile as sf, json, subprocess, os
from scipy import signal
import os
D=os.environ.get('PIANO_SAMPLES','samples'); O=os.path.join(os.environ.get('PIANO_COMPARE_OUT','compare-out'),'assets')
LIBS={'iowa':'Iowa Steinway B','sal':'Salamander Yamaha C5'}
NOTES=['C2','C4','C6']; DYNS=['pp','mf','ff']
SECS=8.0
#plt.rcParams.update({'font.size':9,'axes.facecolor':'#fbfaf7','figure.facecolor':'white','axes.edgecolor':'#bbb','axes.grid':True,'grid.color':'#e6e3dc','grid.linewidth':0.6})
COL={'orig':'#1f2a44','fit':'#d9622b','stock':'#7a9e7e'}
def load(p, sr_to=48000):
    x,sr=sf.read(p,always_2d=True)
    if sr!=sr_to:
        x=signal.resample_poly(x,sr_to,sr,axis=0)
    return x[:int(SECS*sr_to)], sr_to
def mono(x): return x.mean(1)
def env_db(m,sr,win=0.02):
    n=int(win*sr); k=len(m)//n
    e=np.sqrt((m[:k*n].reshape(k,n)**2).mean(1))
    return np.arange(k)*win, 20*np.log10(e+1e-9)
def thirds(m,sr,t0=0.0,t1=2.0):
    seg=m[int(t0*sr):int(t1*sr)]
    f,P=signal.welch(seg,sr,nperseg=8192)
    cs=25*2**(np.arange(29)/3); out=[]
    for c in cs:
        sel=(f>=c*0.891)&(f<c*1.122)
        out.append(10*np.log10(P[sel].mean()+1e-20) if sel.any() else np.nan)
    return cs,np.array(out)
KEYS={'C2':36,'C4':60,'C6':84}
def partial_levels(mo,others,sr,key):
    w=int(1.0*sr); st=int(0.03*sr)
    win=np.hanning(w); N=1<<18
    specs=[np.abs(np.fft.rfft(m[st:st+w]*win,N)) for m in [mo]+others]
    f=np.fft.rfftfreq(N,1/sr); f0=440*2**((key-69)/12)
    So=specs[0]; ns=[]; levels=[[] for _ in specs]; fn=f0
    B=0.0
    for n in range(1,60):
        pred=n*f0*np.sqrt(1+B*n*n)
        if pred>min(12000,0.45*sr): break
        sel=(f>pred*0.97)&(f<pred*1.03)
        i=np.where(sel)[0]; j=i[So[i].argmax()]; fpk=f[j]
        if n>=3: B=max(0.0,((fpk/(n*f0))**2-1)/(n*n))
        for k,S in enumerate(specs):
            sel2=(f>fpk*0.988)&(f<fpk*1.012)
            levels[k].append(20*np.log10(S[sel2].max()+1e-12))
        ns.append(n)
    L=[np.array(l) for l in levels]; top=L[0].max()
    keep=L[0]>top-50
    return np.array(ns),[l-top for l in L],keep
def centroid(m,sr,t,w=0.1):
    seg=m[int(t*sr):int((t+w)*sr)]*np.hanning(int(w*sr))
    S=np.abs(np.fft.rfft(seg)); f=np.fft.rfftfreq(len(seg),1/sr)
    return float((S*f).sum()/(S.sum()+1e-12))
def decay_times(t,e):
    s=np.convolve(e,np.ones(5)/5,mode='same'); top=s[:15].max(); i0=int(s[:15].argmax())
    def when(d):
        idx=np.where(s[i0:]<top-d)[0]; return float(t[i0+idx[0]]) if len(idx) else None
    return when(20),when(40)
def mp3(x,sr,name):
    p=f'{O}/{name}.wav'; sf.write(p,np.clip(x,-1,1),sr,subtype='PCM_16')
    subprocess.run(['ffmpeg','-loglevel','error','-y','-i',p,'-b:a','128k',f'{O}/{name}.mp3'],check=True); os.remove(p)
