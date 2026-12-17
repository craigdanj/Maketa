# pd2.py DIR... : C4/C6 partial decays (dB/s) and early levels for stock renders in DIR/{n}-mf.wav vs sal & iowa
import sys,numpy as np
import os
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from cmplib import *
from pdecay_lib import lv
for n,ns,B in [('C4',[1,2,3,4,6,8,10,12,15,18,22],2.6e-4),('C6',[1,2,3,4,5,6],2.1e-3),('C2',[2,4,8,12,18,25,35,45],1e-4)]:
    key=KEYS[n]; f0=440*2**((key-69)/12)
    print(n,'mf partials',ns)
    for name,p in [('sal',f'{D}/sal_t/{n}-mf.wav'),('iowa',f'{D}/iowa_t/{n}-mf.wav')]+[(d.split('/')[-1],f'{d}/{n}-mf.wav') for d in sys.argv[1:]]:
        x,sr=load(p); m=mono(x); m=m[int(np.argmax(np.abs(m)>np.abs(m).max()*0.1)):]
        a=lv(m,sr,0.05,f0,B,ns); b=lv(m,sr,1.5,f0,B,ns)
        print(f'  {name:10} lvl',np.round(a-a.max()).astype(int),' dB/s',np.round((a-b)/1.45).astype(int))
