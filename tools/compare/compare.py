import numpy as np, soundfile as sf, json, subprocess, os
from scipy import signal
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import os
D=os.environ.get('PIANO_SAMPLES','samples'); O=os.path.join(os.environ.get('PIANO_COMPARE_OUT','compare-out'),'assets')
LIBS={'iowa':'Iowa Steinway B','sal':'Salamander Yamaha C5'}
NOTES=['C2','C4','C6']; DYNS=['pp','mf','ff']
SECS=8.0
plt.rcParams.update({'font.size':9,'axes.facecolor':'#fbfaf7','figure.facecolor':'white','axes.edgecolor':'#bbb','axes.grid':True,'grid.color':'#e6e3dc','grid.linewidth':0.6})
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
rows=[]; stock_done=set()
for lib,libname in LIBS.items():
    for n in NOTES:
        for d in DYNS:
            o,sr=load(f'{D}/{lib}_t/{n}-{d}.wav'); f,_=load(f'{D}/render2/{lib}-fit-{n}-{d}.wav'); s,_=load(f'{D}/render2/stock-{n}-{d}.wav')
            L=min(len(o),len(f)); o,f=o[:L],f[:L]; s=s[:L]
            mo,mf_,ms=mono(o),mono(f),mono(s)
            ref=np.sqrt((mo[:sr]**2).mean())
            gf=ref/np.sqrt((mf_[:sr]**2).mean()); gs=ref/np.sqrt((ms[:sr]**2).mean())
            f*=gf; s*=gs; mf_*=gf; ms*=gs
            # one gain per library so all files sit at a good listening level together
            rows.append(dict(lib=lib,libname=libname,note=n,dyn=d,o=o,f=f,s=s,mo=mo,mf=mf_,ms=ms))
for lib in LIBS:
    peak=max(max(np.abs(r['o']).max(),np.abs(r['f']).max(),np.abs(r['s']).max()) for r in rows if r['lib']==lib)
    for r in rows:
        if r['lib']==lib:
            g=0.89/peak
            for k in ['o','f','s','mo','mf','ms']: r[k]=r[k]*g
summary=[]
for r in rows:
    sr=48000; key=f"{r['lib']}-{r['note']}-{r['dyn']}"
    mp3(r['o'],sr,key+'-orig'); mp3(r['f'],sr,key+'-fit')
    sk=f"stock-{r['lib']}-{r['note']}-{r['dyn']}"; mp3(r['s'],sr,sk)
    t,eo=env_db(r['mo'],sr); _,ef=env_db(r['mf'],sr); _,es=env_db(r['ms'],sr)
        # spectral shape distance: level-free, so remove the mean difference first
    ns,(po,pf,ps),keep=partial_levels(r['mo'],[r['mf'],r['ms']],sr,KEYS[r['note']])
    def dist(a):
        d=(a-po)[keep]; d=d-d.mean(); return float(np.sqrt((d**2).mean()))
    co=[centroid(r['mo'],sr,x) for x in (0.05,1.0)]; cf=[centroid(r['mf'],sr,x) for x in (0.05,1.0)]; cst=[centroid(r['ms'],sr,x) for x in (0.05,1.0)]
    d20o,d40o=decay_times(t,eo); d20f,d40f=decay_times(t,ef); d20s,d40s=decay_times(t,es)
    summary.append(dict(key=key,lib=r['lib'],libname=r['libname'],note=r['note'],dyn=r['dyn'],stock=sk,
        tone_fit=round(dist(pf),1),tone_stock=round(dist(ps),1),partials=int(keep.sum()),
        bright_o=[round(c) for c in co],bright_f=[round(c) for c in cf],bright_s=[round(c) for c in cst],
        d20=[d20o,d20f,d20s],d40=[d40o,d40f,d40s]))
    # figure: spectrograms (orig, fitted), envelope overlay, tone overlay
    fig=plt.figure(figsize=(11,5.6)); gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=0.38,wspace=0.18)
    for i,(m,lab) in enumerate([(r['mo'],'Original'),(r['mf'],'Ichos Piano (fitted)')]):
        ax=fig.add_subplot(gs[0,i]); fr,tt,S=signal.spectrogram(m,sr,nperseg=4096,noverlap=3584)
        ax.pcolormesh(tt,fr,10*np.log10(S+1e-16),vmin=-140,vmax=-40,shading='auto',cmap='magma',rasterized=True)
        ax.set_yscale('symlog',linthresh=300); ax.set_ylim(30,16000); ax.set_title(lab,loc='left',fontweight='bold'); ax.set_xlabel('seconds'); ax.grid(False)
        ax.set_yticks([100,300,1000,3000,10000]); ax.set_yticklabels(['100','300','1k','3k','10k'])
    ax=fig.add_subplot(gs[1,0])
    for e,c,lab in [(eo,'orig','Original'),(ef,'fit','Fitted'),(es,'stock','Stock Concert Grand')]:
        ax.plot(t,e-eo[:15].max(),color=COL[c],lw=1.3 if c!='stock' else 1.0,label=lab,alpha=1 if c!='stock' else 0.8)
    ax.set_ylim(-75,5); ax.set_xlim(0,SECS); ax.set_title('Loudness over time (dB)',loc='left',fontweight='bold'); ax.set_xlabel('seconds'); ax.legend(frameon=False,loc='upper right')
    ax=fig.add_subplot(gs[1,1])
    off_f=(pf-po)[keep].mean(); off_s=(ps-po)[keep].mean()
    for a,c,lab,off in [(po,'orig','Original',0),(pf,'fit','Fitted',off_f),(ps,'stock','Stock',off_s)]:
        ax.plot(ns,a-off,color=COL[c],lw=1.4 if c!='stock' else 1.0,marker='o',ms=3,label=lab,alpha=1 if c!='stock' else 0.8)
    ax.set_ylim(-55,5); ax.set_xlim(0.5,max(ns)+0.5); ax.set_title('Partial levels, first second (dB)',loc='left',fontweight='bold'); ax.set_xlabel('partial number')
    fig.savefig(f'{O}/{key}.png',dpi=72,bbox_inches='tight'); plt.close(fig)
json.dump(summary,open(os.path.join(os.environ.get('PIANO_COMPARE_OUT','compare-out'),'summary.json'),'w'),indent=1)
for s in summary: print(s['key'], 'tone err fit',s['tone_fit'],'stock',s['tone_stock'],'| bright@1s o/f/s',s['bright_o'][1],s['bright_f'][1],s['bright_s'][1],'| -20dB',s['d20'],'| -40dB',s['d40'])
