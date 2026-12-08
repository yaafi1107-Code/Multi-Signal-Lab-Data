from dataclasses import dataclass
from pathlib import Path
from functools import lru_cache
import numpy as np
import pandas as pd
import h5py

KEYS=dict(beef='Dataset for electronic',pork='The dataset for pork',nh3_h2='NH3H2',explosives='Mixed explosives',polymer='Multi-Task',staircase='Staircase',calibration='Calibration',fruit='MOS-Based')
@dataclass
class RecordingV2:
    dataset:str; id:str; axis:np.ndarray; raw:np.ndarray; channels:list; unit:str; source:str; target:object=None; group:object=None
    def __post_init__(self):
        self.raw=np.asarray(self.raw,dtype=float); self.axis=np.asarray(self.axis,dtype=float)
        if self.raw.ndim!=2 or len(self.axis)!=len(self.raw) or len(self.channels)!=self.raw.shape[1]: raise ValueError('Shape mismatch')
        self.raw.setflags(write=False); self.axis.setflags(write=False)
    
    @property
    def regular(self):

        axis = np.asarray(self.axis, dtype=float)

        if axis.ndim != 1:
            return False

        if len(axis) < 2:
            return False

        if not np.isfinite(axis).all():
            return False

        if self.unit == "timestamp":
            return False

        dt = np.diff(axis)

        if not np.all(dt > 0):
            return False

        return bool(
            np.allclose(
                dt,
                np.median(dt),
                rtol=1e-5,
                atol=1e-8
            )
        )

    @property
    def fs(self):

        if not self.regular:
            return None

        return float(
            1.0 / np.median(np.diff(self.axis))
        )

    @property
    def capabilities(self): return dict(spectrum=self.regular,hz=self.regular and self.unit=='s',stft=self.regular and self.unit in ('s','sample_index') and self.dataset!='explosives',ml=self.dataset in ('beef','nh3_h2'),generic_only=self.dataset=='explosives')

def files(d,ext): return sorted(f for f in d.rglob('*.'+ext) if not any(p.startswith('.') or p=='__MACOSX' for p in f.parts))
@lru_cache(maxsize=8)
def table(f,sheet=0,header=0): return pd.read_excel(f,sheet_name=sheet,header=header) if str(f).endswith('xlsx') else pd.read_csv(f,header=header)
class Registry:
    def __init__(self,root): self.root=Path(root); self.dirs={k:next(self.root.glob(v+'*'),None) for k,v in KEYS.items()}
    def entries(self,k):
        d=self.dirs[k];
        if d is None: raise ValueError('Dataset directory missing')
        if k=='beef': return pd.ExcelFile(files(d,'xlsx')[0]).sheet_names
        if k=='pork': return [str(f.relative_to(d)) for f in files(d,'csv')]
        if k=='nh3_h2': return [str(i) for i in range(len(table(files(d,'csv')[0]))//1501)]
        if k=='explosives':
            with h5py.File(files(d,'h5')[0]) as h: return [str(i) for i in range(h['dataset_1'].shape[0])]
        if k=='polymer': return [str(i) for i in range(8)]
        if k=='staircase': return [str(i) for i in range(len(table(d/'data.xlsx',header=None)))]
        return [str(f.relative_to(d)) for f in files(d,'txt' if k=='calibration' else 'csv') if f.name.lower()!='readme.txt']
    def load(self,k,rid):
        d=self.dirs[k]; rid=str(rid)
        if rid not in self.entries(k): raise ValueError('Unknown recording')
        unit='s'; target=None; group=None
        if k=='beef':
            f=files(d,'xlsx')[0]; t=table(f,rid); cols=[c for c in t if str(c).startswith('MQ')]; x=t[cols]; a=t.Minute.to_numpy()*60; target=t.TVC.to_numpy(); group=rid
        elif k=='pork':
            f=d/rid; x=table(f,header=None).copy(); x.columns=['MQ2','MQ4','MQ6','MQ9','MQ135','MQ136','MQ137','MQ138','temperature','humidity']; a=np.arange(len(x))*2; target=f.stem.split('_')[0]
        elif k=='nh3_h2':
            f=files(d,'csv')[0]; t=table(f).iloc[int(rid)*1501:(int(rid)+1)*1501]; x=t.iloc[:,:10]; a=np.arange(len(x)); unit='sample_index'; target=t[['Gas A','Gas B']].iloc[0].to_numpy(); group=tuple(target)
            if not (t[['Gas A','Gas B']].to_numpy()==target).all(): raise ValueError('Inconsistent block target')
        elif k=='explosives':
            f=files(d,'h5')[0];
            with h5py.File(f) as h: x=pd.DataFrame(h['dataset_1'][int(rid)].T,columns=['environment']+[f'waveform_{j}' for j in range(1,7)])
            a=np.arange(len(x))
        elif k=='polymer':
            f=files(d,'xlsx')[0]; x=table(f,header=None).iloc[2:,int(rid)*7:(int(rid)+1)*7].copy(); x.columns=[f'Sensor {j+1}' for j in range(7)]; a=np.arange(len(x)); unit='sample_index'
        elif k=='staircase':
            f=d/'data.xlsx'; x=pd.DataFrame(table(f,header=None).iloc[int(rid)].to_numpy().reshape(30,15).T,columns=[f'Sensor {j+1}' for j in range(30)]); a=2.6+.2*np.arange(15); unit='V'; target=table(d/'label.xlsx',header=None).iloc[int(rid),0]
        
        elif k == "calibration":

            f = d / rid

            rows = []

            for line in f.read_text(
                encoding="utf-8",
                errors="replace"
            ).splitlines():

                values = line.split()

                if len(values) >= 51:

                    rows.append(values)

            if not rows:

                raise ValueError(
                    f"Empty calibration recording: {rid}"
                )

            t = pd.DataFrame(rows)

            # Preserve the original acquisition order.

            timestamp_text = (
                t[2].astype(str).str.strip()
                + " "
                + t[3].astype(str).str.strip()
            )

            timestamps = pd.to_datetime(
                timestamp_text,
                format="mixed",
                errors="coerce"
            )

            valid_timestamps = timestamps.notna()

            if valid_timestamps.any():

                reference = timestamps.loc[
                    valid_timestamps
                ].iloc[0]

                a = (
                    timestamps - reference
                ).dt.total_seconds().to_numpy(
                    dtype=float
                )

            else:

                a = np.full(
                    len(t),
                    np.nan,
                    dtype=float
                )

            # Preserve all 46 original measurement columns.

            x = t.iloc[:, 5:51].apply(
                pd.to_numeric,
                errors="coerce"
            ).copy()

            if x.shape[1] != 46:

                raise ValueError(
                    "Calibration requires 46 channels."
                )

            # Retain existing channel identifiers for
            # compatibility with the learning modules.
            # Physical channel roles remain unverified.

            x.columns = [

                f"env_{j+1}"
                for j in range(7)

            ] + [

                f"gas_{j+1}"
                for j in range(39)

            ]

            unit = "s"

            # Metadata must be verified separately.

            target = None

            group = None

        else:
            f=d/rid; t=table(f); v=t.value.str.split(':',n=1,expand=True); x=v[1].str.split(',',expand=True).apply(pd.to_numeric,errors='coerce'); x.columns=[f'channel_{j+1}' for j in range(x.shape[1])]; a=pd.to_datetime(t.created_at,utc=True).astype('int64').to_numpy()/1e9; unit='timestamp'; target=None
        return RecordingV2(k,rid,a,x.apply(pd.to_numeric,errors='coerce').to_numpy(),list(x.columns),unit,str(f.relative_to(self.root)),target,group)
