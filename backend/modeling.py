import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.linear_model import Ridge
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import mean_squared_error,accuracy_score,silhouette_score

def guard(dataset):
    if dataset not in ('beef','nh3_h2','calibration','pork','staircase','fruit'): raise ValueError('Modeling prohibited or labels unavailable')

def pca(dataset,X):
    guard(dataset); s=StandardScaler().fit_transform(X); m=PCA(svd_solver='full').fit(s); return dict(scores=m.transform(s),variance=m.explained_variance_ratio_,loadings=m.components_)

def grouped_model(dataset,X,y,groups,method='ridge',folds=5):
    guard(dataset); X=np.asarray(X); y=np.asarray(y); groups=np.asarray(groups)
    if groups.ndim!=1 or len(np.unique(groups))<2: raise ValueError('Verified independent groups required')
    if len(X)!=len(y) or len(y)!=len(groups): raise ValueError('Length mismatch')
    cv=GroupKFold(min(folds,len(np.unique(groups)))); results=[]; rng=np.random.default_rng(42)
    for tr,te in cv.split(X,y,groups):
        assert not set(groups[tr]) & set(groups[te]); make=lambda:make_pipeline(StandardScaler(),{'ridge':Ridge(),'lda':LinearDiscriminantAnalysis(),'knn':KNeighborsClassifier(n_neighbors=min(5,len(tr)))}[method]); metric=mean_squared_error if method=='ridge' else accuracy_score
        model=make().fit(X[tr],y[tr]); pred=model.predict(X[te]); null=make().fit(X[tr],rng.permutation(y[tr])).predict(X[te]); results.append(dict(metric=float(metric(y[te],pred)),permutation=float(metric(y[te],null)),train_groups=list(np.unique(groups[tr])),test_groups=list(np.unique(groups[te]))))
    return results

def drift_fit(dataset,reference,shifted,method='additive'):
    if dataset!='calibration': raise ValueError('Calibration only')
    a,b=np.asarray(reference),np.asarray(shifted)
    if a.shape!=b.shape: raise ValueError('Matched calibration pairs required')
    if method=='additive': scale=np.ones(a.shape[1]); offset=np.mean(a-b,axis=0)
    elif method=='ratio':
        if np.any(abs(b.mean(0))<1e-12): raise ValueError('Zero denominator')
        scale=a.mean(0)/b.mean(0); offset=np.zeros_like(scale)
    elif method=='affine':
        den=np.sum((b-b.mean(0))**2,axis=0)
        if np.any(den<1e-12): raise ValueError('Constant calibration feature')
        scale=np.sum((b-b.mean(0))*(a-a.mean(0)),axis=0)/den; offset=a.mean(0)-scale*b.mean(0)
    else: raise ValueError('Unknown method')
    return scale,offset

def silhouette(dataset,X,labels):
    if dataset!='calibration': raise ValueError('Calibration only')
    return silhouette_score(StandardScaler().fit_transform(X),labels)
