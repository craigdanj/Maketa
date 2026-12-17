import sys, numpy as np, soundfile as sf
src, dst, secs = sys.argv[1], sys.argv[2], float(sys.argv[3])
x, sr = sf.read(src, always_2d=True)
m = x.mean(1); w = int(0.005*sr)
rms = np.sqrt(np.array([ (m[i:i+w]**2).mean() for i in range(0, len(m)-w, w)]))
i = int(np.argmax(rms >= 0.25*rms.max())); lim = max(0, i-8)
while i > lim and rms[i-1] < rms[i] and rms[i-1] > 0.03*rms.max(): i -= 1
on = max(0, i*w - int(0.05*sr))
y = x[on:on+int(secs*sr)]
sf.write(dst, y, sr, subtype='PCM_24')
