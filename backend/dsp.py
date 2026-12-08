import numpy as np
from scipy import signal,ndimage,stats,integrate
import time

def clean(raw, sentinel=None, max_gap=3, spike_sigma=8):
    x=np.array(raw,float,copy=True); invalid=~np.isfinite(x)
    if sentinel is not None: invalid |= x==sentinel
    x[invalid]=np.nan; spikes=np.zeros(len(x),bool)
    for i in range(2,len(x)-2):
        w=np.r_[x[i-2:i],x[i+1:i+3]]; w=w[np.isfinite(w)]
        if len(w)<4 or not np.isfinite(x[i]): continue
        m=np.median(w); s=1.4826*np.median(abs(w-m));
        if s>0 and abs(x[i]-m)>spike_sigma*s: spikes[i]=True
    x[spikes]=np.nan; bad=~np.isfinite(x); fixed=0
    for run in np.split(np.flatnonzero(bad),np.where(np.diff(np.flatnonzero(bad))!=1)[0]+1):
        if len(run) and len(run)<=max_gap and run[0]>0 and run[-1]<len(x)-1:
            l,r=run[0]-1,run[-1]+1; x[run]=np.interp(run,[l,r],[x[l],x[r]]); fixed+=len(run)
    finite=x[np.isfinite(x)]; return x,dict(n_invalid=int(invalid.sum()),n_spikes=int(spikes.sum()),n_corrected=fixed,excluded=not np.isfinite(x).all(),quasi_constant=bool(len(finite)==0 or np.std(finite)<=1e-12),repeat_pct=float(100*np.mean(np.diff(x)==0)) if len(x)>1 else 0)

def require(x):
    x=np.asarray(x,float)
    if len(x)<2 or not np.isfinite(x).all(): raise ValueError('Cleaned signal contains unresolved gaps or is too short')
    return x

def baseline(x,mode='none',n=5,detrend=False):
    x=require(x); b=x[:n]; m=b.mean(); s=b.std();
    if mode=='difference': x=x-m
    elif mode=='relative':
        if abs(m)<1e-12: raise ValueError('Zero baseline')
        x=(x-m)/m
    elif mode=='zscore':
        if s<1e-12: raise ValueError('Constant baseline')
        x=(x-m)/s
    elif mode!='none': raise ValueError('Unknown baseline')
    return signal.detrend(x) if detrend else x.copy()

def convolution(x,h,mode='same',boundary='zero'):
    x=require(x); h=np.asarray(h,float)
    if not len(h) or not np.isfinite(h).all(): raise ValueError('Invalid kernel')
    if boundary=='zero': return signal.convolve(x,h,mode=mode)
    if mode!='same': raise ValueError('Nonzero boundary only supports same')
    p=len(h)//2; q=len(h)-1-p; return signal.convolve(np.pad(x,(p,q),mode=boundary),h,mode='valid')

def filter_signal(rec,x,method='moving_average',window=5,cutoff=.1,high=.2,order=3,zero_phase=True):
    x=require(x); start=time.perf_counter(); w=int(window); h=None; sos=None; nonlinear=False
    if w<1 or w>len(x) or w%2==0: raise ValueError('Use odd window within signal length')
    if rec.dataset=='explosives' and method not in ('moving_average','gaussian','savgol','median','hampel','trimmed_mean','detrend'): raise ValueError('Restricted generic waveform mode')
    if method=='moving_average': h=np.ones(w)/w
    elif method=='gaussian': h=signal.windows.gaussian(w,max(w/6,.5)); h/=h.sum()
    elif method=='savgol': h=signal.savgol_coeffs(w,min(2,w-1))
    elif method=='median': y=ndimage.median_filter(x,size=w,mode='nearest'); nonlinear=True
    elif method in ('hampel','trimmed_mean'):
        a=np.lib.stride_tricks.sliding_window_view(np.pad(x,w//2,mode='edge'),w); m=np.median(a,axis=1); mad=1.4826*np.median(abs(a-m[:,None]),axis=1); y=np.where(abs(x-m)>3*mad,m,x) if method=='hampel' else stats.trim_mean(a,.2,axis=1); nonlinear=True
    elif method=='detrend': y=signal.detrend(x)
    elif method.startswith(('fir_','butterworth')):
        if not rec.capabilities['hz']: raise ValueError('Hz filter requires regular time axis')
        typ=method.split('_')[-1]; typ={'lp':'lowpass','hp':'highpass','bp':'bandpass','butterworth':'lowpass'}.get(typ,typ); c=[cutoff,high] if typ=='bandpass' else cutoff
        if method.startswith('fir_'): h=signal.firwin(w,c,fs=rec.fs,pass_zero=typ)
        else: sos=signal.butter(order,c,btype=typ,fs=rec.fs,output='sos'); y=signal.sosfiltfilt(sos,x) if zero_phase else signal.sosfilt(sos,x)
    else: raise ValueError('Unknown filter')
    if h is not None: y=convolution(x,h,boundary='reflect')
    r=x-y; out=dict(filtered=y,residual=r,diagnostic='non-LTI' if nonlinear else 'no global LTI response' if h is None and sos is None else 'interior LTI response; boundary effects excluded',metrics=dict(rms_raw=float(np.sqrt(np.mean(x*x))),rms_filtered=float(np.sqrt(np.mean(y*y))),baseline_std=float(np.std(x[:min(5,len(x))])),roughness_ratio=float(np.mean(np.diff(y)**2)/max(np.mean(np.diff(x)**2),1e-30)),residual_rmse=float(np.sqrt(np.mean(r*r))),peak_shift_samples=int(np.argmax(y)-np.argmax(x)),peak_amplitude_change_pct=float(100*(np.max(y)-np.max(x))/max(abs(np.max(x)),1e-30)),auc_change_pct=float(100*(integrate.trapezoid(y,rec.axis)-integrate.trapezoid(x,rec.axis))/max(abs(integrate.trapezoid(x,rec.axis)),1e-30)),execution_time_ms=(time.perf_counter()-start)*1000))
    if rec.regular and (h is not None or sos is not None):
        if h is not None: f,H=signal.freqz(h,fs=rec.fs); H*=np.exp(2j*np.pi*f/rec.fs*(len(h)//2))
        else:
            f,H=signal.sosfreqz(sos,fs=rec.fs)
            if zero_phase: H=abs(H)**2+0j
        phase=np.unwrap(np.angle(H)); out['response']=dict(f=f,db=20*np.log10(np.maximum(abs(H),1e-15)),phase=phase,group_delay=-np.gradient(phase,2*np.pi*f/rec.fs))
    else: out['local_deviation']=abs(r)
    return out

def spectrum(rec,x,window='hann',nfft=None):
    x=require(x)
    if not rec.capabilities['spectrum']: raise ValueError('Spectrum blocked: nonregular axis')
    n=len(x); nfft=n if nfft is None else int(nfft)
    if nfft<n or nfft>2**20: raise ValueError('Invalid NFFT')
    w=signal.get_window('boxcar' if window=='rectangular' else window,n); z=x*w; F=np.fft.rfft(z,nfft); amp=abs(F)/w.sum(); amp[1:-1 if nfft%2==0 else None]*=2
    energy=np.sum(abs(np.fft.fft(z,nfft))**2)/nfft
    return dict(f=np.fft.rfftfreq(nfft,1/rec.fs),amplitude=amp,physical_resolution=rec.fs/n,grid_spacing=rec.fs/nfft,parseval_error=float(abs(np.sum(z*z)-energy)),unit={'s':'Hz','V':'cycles/V','sample_index':'cycles/sample'}[rec.unit])

def manual_dft(x):
    x=require(x); n=len(x)
    if n>2048: raise ValueError('Manual DFT limited to 2048 points')
    return np.exp(-2j*np.pi*np.outer(np.arange(n),np.arange(n))/n)@x

def welch(rec,x,nperseg=128,overlap=None):
    if not rec.regular: raise ValueError('Irregular axis')
    n=min(nperseg,len(x)); f,p=signal.welch(require(x),fs=rec.fs,nperseg=n,noverlap=overlap); return dict(f=f,psd=p)

def stft(rec,x,nperseg=64):
    if not rec.capabilities['stft']: raise ValueError('STFT blocked')
    f,t,z=signal.stft(require(x),fs=rec.fs,nperseg=min(nperseg,len(x))); return dict(f=f,t=t,power=abs(z)**2)

def features(rec,x):
    if rec.dataset=='explosives': raise ValueError('Restricted generic waveform mode')
    x=require(x); out=dict(mean=x.mean(),std=x.std(),min=x.min(),max=x.max(),delta=x[-1]-x[0],auc=integrate.trapezoid(x,rec.axis))
    if np.all(np.diff(rec.axis)>0): out['max_derivative']=max(abs(np.diff(x)/np.diff(rec.axis)))
    if rec.regular:
        s=spectrum(rec,x); a=s['amplitude']**2; out.update(dominant_frequency=s['f'][np.argmax(a[1:])+1],spectral_centroid=np.dot(a,s['f'])/max(a.sum(),1e-30))
    return out
