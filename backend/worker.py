import sys,json,traceback,os
from pathlib import Path
import numpy as np
from .data import Registry,KEYS
from . import dsp

def serial(v):
    if isinstance(v,np.ndarray): return serial(v.tolist())
    if isinstance(v,np.generic): return serial(v.item())
    if isinstance(v,float) and not np.isfinite(v): return None
    if isinstance(v,dict): return {k:serial(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [serial(x) for x in v]
    return v
def convolution_lab(rec, x, p):
    from scipy import signal
    if not rec.regular or rec.unit == 'timestamp':
        raise ValueError('Convolution lab requires regular sampling')
    h = np.asarray([float(v.strip()) for v in p['kernel_text'].split(',')], dtype=float)
    mode, boundary = p.get('mode','same'), p.get('boundary','zero')
    if not 1 <= len(h) <= min(101, len(x)) or not np.isfinite(h).all():
        raise ValueError('Kernel must contain 1 to 101 finite coefficients, no longer than signal')
    if mode not in ('same','full','valid') or boundary not in ('zero','reflect','edge'):
        raise ValueError('Invalid convolution options')
    if boundary != 'zero' and mode != 'same':
        raise ValueError('Reflect and edge require same mode')
    if boundary != 'zero' and len(h) % 2 == 0:
        raise ValueError('Reflect and edge require odd kernel length for centered alignment')
    y = dsp.convolution(x,h,mode=mode,boundary=boundary)
    padded = x if boundary == 'zero' else np.pad(x,(len(h)//2,len(h)-1-len(h)//2),mode=boundary)
    manual = np.convolve(padded,h,mode=mode if boundary=='zero' else 'valid')
    start = {'full':0,'same':(len(h)-1)//2,'valid':len(h)-1}[mode]
    if boundary != 'zero': start = (len(h)-1)//2
    axis = rec.axis[0] + (np.arange(len(y))+start)*(rec.axis[1]-rec.axis[0])
    if boundary != 'zero': axis = rec.axis.copy()
    f,H = signal.freqz(h,worN=512,fs=1.0)
    return dict(axis=axis,output=y,kernel=h,kernel_axis=np.arange(len(h)),mode=mode,boundary=boundary,unit=rec.unit,output_length=len(y),max_error=float(np.max(np.abs(y-manual))),frequency=f,db=20*np.log10(np.maximum(np.abs(H),1e-12)),delay_samples=(len(h)-1)/2 if np.allclose(h,h[::-1]) else None)

def stft_display(rec, x, p, audit):
    import matplotlib
    if rec.dataset in ('fruit', 'staircase', 'explosives') or not rec.capabilities['stft'] or audit['excluded']:
        raise ValueError('STFT blocked: incompatible axis or excluded signal')
    n = int(p.get('nperseg', 64))
    overlap = int(p.get('noverlap', n//2))
    if not 4 <= n <= min(len(x), 256) or not 0 <= overlap < n:
        raise ValueError('Invalid segment length or overlap')
    from scipy import signal
    f,t,z = signal.stft(dsp.require(x), fs=rec.fs, window='hann', nperseg=n, noverlap=overlap)
    power = np.abs(z)**2
    # Relative dB; no assertion that this is a PSD.
    peak = float(power.max())
    db = 10*np.log10(np.maximum(power/max(peak, np.finfo(float).tiny), 1e-8))
    # Display-only max pooling, preserving actual STFT grid in response.
    groups = np.array_split(np.arange(len(t)), min(160,len(t)))
    display = np.stack([db[:,g].max(axis=1) for g in groups],axis=1)
    colors = (matplotlib.colormaps['viridis'](np.clip((display+80)/80,0,1))[...,:3]*255).astype(np.uint8)
    return dict(f=f,t=t,power=power,display_rgb=colors,display_t=[float(t[g].mean()) for g in groups],nperseg=n,noverlap=overlap,axis_unit=rec.unit,frequency_unit='Hz' if rec.unit=='s' else 'cycles/sample',peak_power=peak,display_pooled=len(t)>160)

def feature_lab(rec, x, audit):
    from scipy import signal, integrate
    if rec.dataset == 'explosives':
        raise ValueError('Restricted generic waveform mode')
    if audit['excluded']:
        raise ValueError('Excluded signal: unresolved gaps')
    x = dsp.require(x)
    rows = []
    def add(name, value, unit):
        rows.append(dict(name=name, value=float(value), unit=unit))
    u = 'response (native unit)'
    for name, value in [('Mean', x.mean()), ('STD (population)', x.std()), ('Minimum', x.min()), ('Maximum', x.max()), ('Delta (last-first)', x[-1]-x[0]), ('RMS', np.sqrt(np.mean(x*x)))]:
        add(name, value, u)
    axis = rec.axis
    monotonic = np.isfinite(axis).all() and np.all(np.diff(axis)>0)
    verified = rec.dataset != 'calibration' and rec.unit != 'timestamp'
    notes = []
    if monotonic and verified:
        add('AUC (trapezoid)', integrate.trapezoid(x,axis), u+' x '+rec.unit)
        add('Maximum absolute derivative', np.max(np.abs(np.diff(x)/np.diff(axis))), u+'/'+rec.unit)
    else:
        notes.append('AUC and derivative withheld: asynchronous or unverified axis.')
    if rec.regular and verified and not audit['quasi_constant']:
        fs = rec.fs
        fu = {'s':'Hz','V':'cycles/V','sample_index':'cycles/sample'}[rec.unit]
        z = x-x.mean()
        f, psd = signal.periodogram(z,fs=fs,window='boxcar',detrend=False,scaling='density')
        if np.sum(psd)>0:
            add('Dominant non-DC frequency', f[1+np.argmax(psd[1:])], fu)
            add('Spectral centroid (DC removed)', np.dot(f,psd)/psd.sum(), fu)
        df=fs/len(x)
        for i in range(3):
            lo,hi=i*fs/6,(i+1)*fs/6
            mask=(f>=lo)&((f<hi) if i<2 else (f<=hi+1e-12*fs))
            add(f'Band power [{lo:.6g}, {hi:.6g}'+(']' if i==2 else ')'),psd[mask].sum()*df,u+'^2')
        coeff=np.fft.rfft(x)/len(x)
        for i,v in enumerate(coeff[:5]):
            add(f'DFT {i} real (1/N)',v.real,u)
            add(f'DFT {i} imaginary (1/N)',v.imag,u)
        notes.append('Band powers: equal thirds of Nyquist range, rectangular periodogram of demeaned signal; not chemically calibrated bands.')
    else:
        notes.append('Spectral features withheld: asynchronous, unverified, irregular or quasi-constant signal.')
    return dict(rows=rows,notes=notes,axis_unit=rec.unit,n_samples=len(x),channel_count=len(rec.channels))

def pca_lab(registry, dataset):
    from sklearn.preprocessing import StandardScaler
    from sklearn.decomposition import PCA
    import hashlib
    if dataset not in ('beef', 'pork', 'nh3_h2', 'polymer', 'staircase'):
        raise ValueError('PCA blocked: restricted or unverified dataset schema')
    records, rows, skipped = [], [], []
    schema = None
    seen = set()
    for rid in registry.entries(dataset):
        try:
            rec = registry.load(dataset, rid)
            names = list(rec.channels)
            if len(set(names)) != len(names):
                raise ValueError('Duplicate channel names')
            if schema is not None and names != schema:
                raise ValueError('Inconsistent channel schema')
            raw = np.ascontiguousarray(rec.raw, dtype=np.float64)
            digest = hashlib.sha256(str(raw.shape).encode()+raw.tobytes()).hexdigest()
            if digest in seen:
                raise ValueError('Duplicate waveform')
            row = []
            for j in range(raw.shape[1]):
                x, audit = dsp.clean(raw[:,j].copy())
                if audit.get('excluded') or len(x)<3 or not np.isfinite(x).all():
                    raise ValueError('Unresolved invalid channel')
                row.extend([np.mean(x), np.std(x), np.min(x), np.max(x), np.sqrt(np.mean(x*x))])
            if not np.isfinite(row).all():
                raise ValueError('Nonfinite features')
            schema = names
            seen.add(digest)
            rows.append(row)
            records.append(str(rid))
        except Exception as exc:
            skipped.append(dict(recording=str(rid), reason=str(exc)))
    if len(rows)<3:
        raise ValueError('PCA requires at least three eligible unique recordings')
    X = np.asarray(rows, dtype=float)
    names = np.array([f'{c}__{m}' for c in schema for m in ('mean','std','min','max','rms')])
    keep = np.std(X,axis=0)>1e-12
    if keep.sum()<2:
        raise ValueError('Insufficient nonconstant features')
    X = StandardScaler().fit_transform(X[:,keep])
    names = names[keep]
    pca = PCA(svd_solver='full')
    scores = pca.fit_transform(X)
    if np.linalg.matrix_rank(X)<2:
        raise ValueError('Feature matrix has fewer than two independent dimensions')
    variance = pca.explained_variance_ratio_*100
    loadings = []
    for pc in range(2):
        order = np.argsort(-np.abs(pca.components_[pc]))[:10]
        for j in order:
            loadings.append(dict(pc=pc+1, feature=str(names[j]), weight=float(pca.components_[pc,j])))
    return dict(recordings=records, pc1=scores[:,0], pc2=scores[:,1],
                components=np.arange(1,len(variance)+1), explained_pct=variance,
                cumulative_pct=np.cumsum(variance), loadings=loadings,
                n_records=len(records), n_features=len(names), skipped=skipped,
                note='Exploratory PCA; one row per unique recording, five cleaned amplitude features per channel. No labels or predictive validation.')

def dataset_specific_lab(registry, k, rid, channel):
    rec = registry.load(k, rid)
    if not 0 <= channel < len(rec.channels):
        raise ValueError('Invalid channel')
    axis = np.asarray(rec.axis, dtype=float)
    raw = rec.raw[:, channel]
    dt = np.diff(axis)
    finite = np.isfinite(dt)
    positive = dt[finite & (dt > 0)]
    rows = []
    def add(name, value, unit=''):
        rows.append(dict(name=name, value=value, unit=unit))
    add('Recording', str(rid))
    add('Source', rec.source)
    add('Selected channel', str(rec.channels[channel]))
    add('Samples', len(raw))
    add('Channels', len(rec.channels))
    add('Original axis', rec.unit)
    add('Regular axis', bool(rec.regular))
    add('Invalid axis values', int((~np.isfinite(axis)).sum()))
    add('Repeated axis steps', int((finite & (dt == 0)).sum()))
    add('Negative axis steps', int((finite & (dt < 0)).sum()))
    add('Median positive interval', float(np.median(positive)) if len(positive) else None, rec.unit)
    add('Maximum positive interval', float(np.max(positive)) if len(positive) else None, rec.unit)
    add('Coordinate sampling rate', rec.fs, {'s':'Hz','V':'cycles/V','sample_index':'cycles/sample'}.get(rec.unit,''))
    notes = []
    charts = []
    if k == 'explosives':
        notes.append('Restricted generic waveform DSP only. No labels, target detection, classification or threat assessment.')
        return dict(rows=rows, notes=notes, charts=charts)
    if k == 'beef':
        notes.append('Nominal sampling: 60 s. TVC is a measured target, not a sensor channel or a prediction.')
        target = np.asarray(rec.target, dtype=float).ravel()
        if len(target) == len(axis):
            add('Finite TVC observations', int(np.isfinite(target).sum()))
            charts.append(dict(title='Observed TVC vs recorded time', x=axis, y=target, xunit=rec.unit, yunit='TVC (source units)', scatter=True))
        else:
            notes.append('TVC alignment unavailable; no target plot.')
    elif k == 'pork':
        add('Original sample code', str(rec.target))
        notes.append('Nominal interval: 2 s. Preserve S000–S100 codes; label interpretation conflict unresolved. Do not infer adulteration percentages.')
        notes.append('Environmental channels are not gas channels; select temperature or humidity separately.')
    elif k == 'nh3_h2':
        target = np.asarray(rec.target).ravel()
        if len(target) == 2:
            add('Gas A (source target)', target[0], 'source units')
            add('Gas B (source target)', target[1], 'source units')
        notes.append('No verified physical timestamp. Spectral frequency is cycles/sample, not Hz.')
    elif k == 'polymer':
        notes.append('Resistance array response; sample index only. No verified label or concentration column: supervised learning disabled.')
    elif k == 'staircase':
        notes.append('Independent axis is heater voltage, not time. Hz filters and time STFT disabled.')
        x, audit = dsp.clean(raw.copy())
        if rec.unit == 'V' and rec.regular and len(axis) >= 3 and not audit.get('excluded') and np.isfinite(x).all():
            derivative = np.gradient(x, axis)
            add('Maximum absolute dR/dV', float(np.max(np.abs(derivative))), 'native/V')
            charts.append(dict(title='Cleaned response derivative dR/dV', x=axis, y=derivative, xunit='V', yunit='native/V', scatter=False))
        else:
            notes.append('Derivative blocked: unresolved gaps or invalid voltage axis.')
    elif k == 'calibration':
        add('Raw -5000 sentinel count', int(np.sum(raw == -5000)))
        add('Raw nonfinite count', int((~np.isfinite(raw)).sum()))
        notes.append('Batch identities and physical channel roles remain unverified. Silhouette and drift compensation remain blocked.')
    elif k == 'fruit':
        notes.append('Asynchronous stream. No global FFT/STFT, no timeline interpolation, no cross-stream fusion without verified sample_id and label.')
        if len(dt):
            charts.append(dict(title='Acquisition intervals (observed order)', x=np.arange(1,len(axis)), y=dt, xunit='sample index', yunit='s', scatter=True))
        if len(positive):
            add('Intervals greater than 10x median', int(np.sum(positive > 10*np.median(positive))))
            notes.append('10x median is an exploratory gap flag, not an instrument specification.')
    return dict(rows=rows, notes=notes, charts=charts)

def ml_lab(registry, k):
    if k not in ('beef','nh3_h2'):
        raise ValueError('Supervised learning blocked: no verified target/group protocol')
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    from sklearn.dummy import DummyRegressor
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    import hashlib
    X, Y, groups, seen, excluded = [], [], [], set(), []
    schema = None
    for rid in registry.entries(k):
        rec = registry.load(k,rid)
        target = np.asarray(rec.target,dtype=float)
        if schema is None: schema = tuple(rec.channels)
        if tuple(rec.channels)!=schema or rec.group is None:
            excluded.append(str(rid)); continue
        digest = hashlib.sha256(np.ascontiguousarray(rec.raw).tobytes()).hexdigest()
        if digest in seen:
            excluded.append(str(rid)); continue
        seen.add(digest)
        if k=='beef':
            # Each contemporaneous sensor row predicts its own TVC; no future samples used.
            if target.shape != (len(rec.raw),):
                excluded.append(str(rid)); continue
            mask = np.isfinite(rec.raw).all(axis=1) & np.isfinite(target)
            for row,t in zip(rec.raw[mask],target[mask]):
                X.append(row); Y.append([t]); groups.append(str(rec.group))
        else:
            # One feature vector per complete gas-mixture block.
            if target.shape != (2,) or not np.isfinite(target).all():
                excluded.append(str(rid)); continue
            features=[]
            for channel in rec.raw.T:
                clean,audit=dsp.clean(channel)
                if audit['excluded'] or not np.isfinite(clean).all(): break
                features.extend([clean.mean(),clean.std(),clean.min(),clean.max(),np.sqrt(np.mean(clean**2))])
            if len(features)!=5*len(rec.channels):
                excluded.append(str(rid)); continue
            X.append(features); Y.append(target); groups.append(str(tuple(target)))
    X=np.asarray(X,float); Y=np.asarray(Y,float); groups=np.asarray(groups)
    n_groups=len(np.unique(groups))
    if n_groups<2 or len(X)<3: raise ValueError('Insufficient independent groups for cross-validation')
    pred=np.empty_like(Y); baseline=np.empty_like(Y); perm=np.empty_like(Y); folds=[]
    rng=np.random.default_rng(42)
    for train,test in GroupKFold(n_splits=min(5,n_groups)).split(X,Y,groups):
        assert not set(groups[train]) & set(groups[test])
        model=make_pipeline(StandardScaler(),Ridge(alpha=1.0))
        model.fit(X[train],Y[train]); pred[test]=model.predict(X[test]).reshape(len(test),Y.shape[1])
        dummy=DummyRegressor(strategy='mean').fit(X[train],Y[train]); baseline[test]=dummy.predict(X[test]).reshape(len(test),Y.shape[1])
        model.fit(X[train],Y[train][rng.permutation(len(train))]); perm[test]=model.predict(X[test]).reshape(len(test),Y.shape[1])
        folds.append(dict(train=len(train),test=len(test)))
    rows=[]; charts=[]
    for j,name in enumerate(['TVC'] if k=='beef' else ['Gas A','Gas B']):
        a=Y[:,j]; b=pred[:,j]
        rows.append(dict(target=name,mae=mean_absolute_error(a,b),rmse=np.sqrt(mean_squared_error(a,b)),r2=r2_score(a,b) if np.var(a)>0 else None,mean_baseline_rmse=np.sqrt(mean_squared_error(a,baseline[:,j])),shuffled_baseline_rmse=np.sqrt(mean_squared_error(a,perm[:,j]))))
        charts.append(dict(target=name,actual=a,predicted=b))
    return dict(rows=rows,charts=charts,folds=folds,samples=len(X),groups=n_groups,excluded=excluded,notes='Ridge alpha=1; group-held-out predictions; train-only scaling; single training-row shuffle is a descriptive negative control, not a significance test. Beef uses finite raw contemporaneous rows; NH3-H2 uses cleaned block features.')

def export_snapshot(q):
    import csv, uuid
    from datetime import datetime, timezone
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    p=q.get('params',{})
    results=p.get('results',{})
    if not isinstance(results,dict) or not isinstance(results.get('waveform'),dict):
        raise ValueError('Load a recording before exporting')
    # Restricted dataset: never export derived feature or model caches.
    if q['dataset']=='explosives':
        results={k:v for k,v in results.items() if k=='waveform'}
        results['waveform']={k:v for k,v in results['waveform'].items() if k in ('axis','raw','cleaned','filtered','audit','unit','source','channels')}
    folder=Path('exports').resolve()/('snapshot_'+uuid.uuid4().hex)
    folder.mkdir(parents=True)
    manifest=dict(dataset=q['dataset'],recording=q.get('recording'),channel=q.get('channel'),created_utc=datetime.now(timezone.utc).isoformat(),results=results,notes='Saved GUI cache; no recomputation. Null values mean unavailable. Not an independent scientific validation.')
    (folder/'results.json').write_text(json.dumps(serial(manifest),indent=2,allow_nan=False),encoding='utf-8')
    def leaves(obj,path=''):
        if isinstance(obj,dict):
            for key,val in obj.items(): yield from leaves(val,path+'/'+str(key))
        elif isinstance(obj,list):
            for i,val in enumerate(obj): yield from leaves(val,path+'/'+str(i))
        else: yield path,obj
    with (folder/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f); w.writerow(['json_path','value']); w.writerows(leaves(serial(results)))
    def chart(name,x,series,xlabel,scatter=False):
        if not isinstance(x,list) or not x: return
        fig,ax=plt.subplots(figsize=(9,4.5)); plotted=False
        try:
            for label,y in series:
                if not isinstance(y,list) or len(y)!=len(x): continue
                a=np.asarray(x,float); b=np.asarray(y,float)
                if a.ndim!=1 or b.ndim!=1 or not (np.isfinite(a)&np.isfinite(b)).any(): continue
                if scatter: ax.scatter(a,b,s=8,label=label)
                else: ax.plot(a,b,label=label,linewidth=1)
                plotted=True
            if plotted:
                ax.set_xlabel(xlabel); ax.set_title(name); ax.legend(); fig.tight_layout()
                for ext in ('png','svg'): fig.savefig(folder/(name+'.'+ext),dpi=300)
        finally: plt.close(fig)
    r=results['waveform']; chart('waveform',r.get('axis'),[(k,r.get(k)) for k in ('raw','cleaned','filtered')],str(r.get('unit','axis')))
    for key in ('fft_result','welch_result'):
        s=results.get(key) or {}; s=s.get('spectrum',s)
        chart(key,s.get('f'),[(k,s.get(k)) for k in ('amplitude','psd')],'Frequency (verify axis unit in JSON)')
    for i,c in enumerate((results.get('ml_result') or {}).get('charts',[])):
        chart('prediction_'+str(i),c.get('actual'),[('Predicted',c.get('predicted'))],'Actual',True)
    return dict(files=[str(f) for f in sorted(folder.iterdir())],folder=str(folder))

class Worker:
    def __init__(self,root): self.registry=Registry(root)
    def call(self,q):
        action=q.get('action','list'); k=q.get('dataset','beef')
        if k not in KEYS: raise ValueError('Unknown dataset')
        if action=='list': return {'recordings':self.registry.entries(k)}
        if action=='export_snapshot': return {'export_snapshot':export_snapshot(q)}
        if action=='ml_lab': return {'ml_lab':ml_lab(self.registry,k)}
        if action=='dataset_specific_lab': return {'specific_lab':dataset_specific_lab(self.registry,k,q['recording'],int(q.get('channel',0)))}
        if action=='pca_lab': return {'pca_lab':pca_lab(self.registry,k)}
        if action=='inventory': return {d:len(self.registry.entries(d)) for d in KEYS}
        if k=='explosives' and action not in ('load','clean','filter','fft','convolution','export'): raise ValueError('Restricted generic waveform mode')
        rec=self.registry.load(k,q['recording']); ch=int(q.get('channel',0)); raw=rec.raw[:,ch]; x,audit=dsp.clean(raw,-5000 if k=='calibration' else None)
        audit.update(regular=rec.regular,axis_unit=rec.unit,duplicate_axis=int(len(rec.axis)-len(np.unique(rec.axis))))
        out=dict(axis=rec.axis,raw=raw,cleaned=x,audit=audit,channels=rec.channels,capabilities=rec.capabilities,unit=rec.unit,source=rec.source)
        if action in ('load','clean'): return out
        if action == 'operations':
            from .signal_operations import signal_operations
            out['operations'] = signal_operations(rec, ch, q.get('params', {}))
            return out
        if rec.unit=='timestamp' and action not in ('features',): raise ValueError('Asynchronous stream: global filtering/export/spectral operations disabled')
        x=dsp.baseline(x,q.get('baseline','none'),int(q.get('baseline_n',5)),q.get('detrend',False))
        out['preprocessed']=x
        p=q.get('params',{})
        if action in ('filter','export'):
            result=dsp.filter_signal(rec,x,**p); out.update(result)
            out['metrics']['rms_raw']=float(np.sqrt(np.mean(raw[np.isfinite(raw)]**2)))
            if action=='export':
                import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
                import pandas as pd
                folder=Path('exports').resolve(); folder.mkdir(exist_ok=True); import uuid; prefix=folder/uuid.uuid4().hex
                df=pd.DataFrame(dict(axis=rec.axis,raw=raw,cleaned=out['cleaned'],preprocessed=x,filtered=result['filtered'],residual=result['residual'])); df.to_csv(str(prefix)+'.csv',index=False)
                fig,ax=plt.subplots(figsize=(10,5)); ax.plot(rec.axis,raw,label='Raw'); ax.plot(rec.axis,x,label='Preprocessed'); ax.plot(rec.axis,result['filtered'],label='Filtered'); ax.set_xlabel(rec.unit); ax.legend(); fig.tight_layout(); fig.savefig(str(prefix)+'.png',dpi=300,facecolor='white'); fig.savefig(str(prefix)+'.svg'); plt.close(fig)
                Path(str(prefix)+'.json').write_text(json.dumps(serial(out),allow_nan=False)); out['files']=[str(prefix)+e for e in ('.csv','.png','.svg','.json')]
        elif action=='fft': out['spectrum']=dsp.spectrum(rec,x,**p)
        elif action=='welch': out['spectrum']=dsp.welch(rec,x,**p)
        elif action=='stft':
            if p.get('lab'): out['stft']=stft_display(rec,x,p,audit)
            else: out['stft']=dsp.stft(rec,x,**p)
        elif action=='features':
            if p.get('lab'): out['feature_lab']=feature_lab(rec,x,audit)
            else: out['features']=dsp.features(rec,x)
        elif action=='convolution':
            if p.get('lab'):
                if audit['excluded']: raise ValueError('Excluded signal')
                out['convolution_lab']=convolution_lab(rec,x,p)
            else: out['filtered']=dsp.convolution(x,**p)
        elif action=='compare':
            rows=[]
            for m in ('moving_average','gaussian','savgol','median','hampel','trimmed_mean'):
                a=dsp.filter_signal(rec,x,method=m,**p)['metrics']; score=(1-a['roughness_ratio'])-abs(a['peak_amplitude_change_pct'])/100-abs(a['auc_change_pct'])/100; rows.append(dict(method=m,score=score,**a))
            out['recommendation']=sorted(rows,key=lambda a:-a['score'])
        else: raise ValueError('Unsupported action')
        return out

def main():
    w=Worker(os.environ.get('MSLAB_DATA','Datasets'))
    for line in sys.stdin:
        q={}
        try:
            q=json.loads(line); result=w.call(q); reply=dict(ok=True,result=result)
        except Exception as e: reply=dict(ok=False,error=str(e))
        reply.update(request_id=q.get('request_id'),dataset_generation=q.get('dataset_generation')); print(json.dumps(serial(reply),allow_nan=False),flush=True)
if __name__=='__main__': main()
