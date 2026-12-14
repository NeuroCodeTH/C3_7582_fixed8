"""Read-only 4S156 inputs. The 13-candidate C3 CV and frozen nine-map audit have separate entry points."""
from __future__ import annotations
import csv
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from s17_cst import cst_binding

TAGS = ('m3','m6','m12')
CST = 'cst_load(%)'
FOLD_DIR = 'results/sas_cv_recomputed_cst_r20'


def _folds(s, filepath, patients, *, is_c3, sha=None):
    p = Path(filepath)
    if sha:
        s.require(s.sha(p) == sha, f'15e 分折文件已改变：{p}')
    df = pd.read_csv(p, dtype={'id':str}, encoding='utf-8-sig')[['id','repeat','fold']]
    if is_c3 and (p.parent/'run_manifest.json').is_file():
        settings = s.readj(p.parent/'run_manifest.json').get('settings',{})
        fp = settings.get('assignment_fingerprint')
        if fp:
            fingerprint = importlib.import_module('09_cv_mean_sdc').fingerprint
            matched = fingerprint(df)==fp
            # CSV does not encode pandas object versus StringDtype. Replay only
            # lossless dtype changes, before ID normalization, filtering or sorting.
            if not matched and all(pd.api.types.is_integer_dtype(df[k]) for k in ('repeat','fold')):
                for id_type in (object,pd.StringDtype(storage='python')):
                    typed = df.astype({'id':id_type,'repeat':'int64','fold':'int64'})
                    if fingerprint(typed)==fp:
                        matched=True
                        break
            s.require(matched,'C3 原折号与重算 CST 后归档清单不符')
    ids = df['id'].astype('string').str.strip().str.replace(r'^(\d+)\.0+$',r'\1',regex=True)
    if is_c3 and ids.str.fullmatch(r'\d+').all() and not ids.isin(patients).all():
        ids = s.m._c3_regression()[0].normalize_id(ids)
    s.require(ids.notna().all() and ids.ne('').all(), f'折号表含空 ID：{p}')
    df['id'] = ids.astype(str)
    for col,stop in [('repeat',20),('fold',5)]:
        values = pd.to_numeric(df[col], errors='raise')
        s.require(values.isin(range(1,stop+1)).all(), f'折号表 {col} 必须为 1 至 {stop} 的整数')
        df[col] = values.astype(int)
    s.require(not df.duplicated(['repeat','id']).any(), f'同一患者同轮多折：{p}')
    df = df.loc[df.id.isin(patients)].copy()
    s.require(len(df)==len(patients)*20 and df.groupby('repeat').fold.nunique().eq(5).all(),
              f'{p} 未覆盖全部 {len(patients)} 名患者的 20 轮五折')
    return df.sort_values(['repeat','id']).reset_index(drop=True)


def _c3_table(s, path, *, fdnt=False):
    with path.open(encoding='utf-8-sig',newline='') as stream:
        cols = [c.strip().lower() or f'unnamed: {i}' for i,c in enumerate(next(csv.reader(stream)))]
    s.require(len(cols)==len(set(cols)),f'C3 输入表存在重复列名：{path}')
    data = pd.read_csv(path,header=0,names=cols,dtype=str,encoding='utf-8-sig',low_memory=False)
    labels = [k for k in cols if k in {'id','patient_id','subject_id','participant_id','selected_id',
                                        'sub_id','subject','subjectid','patientid','code_n','_merge_id'}]
    if fdnt and 'id' in cols:
        labels = ['id']
    if not labels and cols[0]=='unnamed: 0':
        labels = [cols[0]]
    s.require(len(labels)==1, f'C3 表须有唯一 ID 列：{path}')
    key = labels[0]
    ids = data.pop(key).astype('string').str.strip()
    if fdnt or ids.str.fullmatch(r'\d+(?:\.0+)?').all():
        ids = s.m._c3_regression()[0].normalize_id(ids)
    data.index = s.m.ids(ids)
    s.require(not (key=='unnamed: 0' and list(data.index)==list(map(str,range(len(data))))),
              f'{path} 首列为连续行号，请核实 ID')
    return data


def _mean_sdc(s, path):
    frame = _c3_table(s,path)
    mean = [k for k in ('mean_sdc','sdc_mean') if k in frame]
    if mean:
        s.require(len(mean)==1,'C3 SDC 出现多个均值列')
        result = pd.to_numeric(frame[mean[0]],errors='raise').astype(float)
    else:
        labels = {}
        for c in frame:
            m = re.fullmatch(r'(?:(?:sdc[_ -]*)?(?:roi|parcel|region|label)[_ -]*)?(\d+)(?:\.0+)?',c)
            if m:
                i = int(m[1])
                s.require(i not in labels,f'SDC 分区 {i} 重复')
                labels[i] = c
        s.require(set(labels)==set(range(1,157)), f'{path} 要求 1–156 各出现一次')
        parcels = frame[[labels[i] for i in range(1,157)]].apply(pd.to_numeric,errors='raise')
        s.require(not np.isinf(parcels.to_numpy(float)).any(),'C3 分区 SDC 出现无穷值')
        result = parcels.mean(axis=1,skipna=False)
    s.require(not np.isinf(result.to_numpy(float)).any(),'C3 平均 SDC 出现无穷值')
    return result


def _clinical_audit(s, d, out, binding):
    cov = list(s.m.C3_COV)
    s.require(len(set(cov))==len(cov)==12 and cov[-3:]==[CST,'mean_fdc','mean_sdc'],
              '必须使用 12 项 C3 基础协变量，包括更新的 CST、mean_fdc 和 mean_sdc')
    cst = Path(binding[1]['source']) if binding is not None else None
    sdc = s.PROJECT/'C3/C3_SDC_NT/4S156/SDC_mean_matrix_4S156.csv'
    detail = {}
    for field,path in ((CST,cst),('mean_sdc',sdc)):
        v = pd.to_numeric(d[field],errors='raise').astype(float)
        s.require(v.nunique()>1 and not np.isinf(v.to_numpy()).any(),f'{field} 缺失、无变异或无穷值')
        if path is None or not path.is_file():
            s.require((s.REF/'frozen9_dataset.csv').is_file(),f'缺少原始 {field} 表和宽表')
            detail[field] = {'source':'frozen9_dataset.csv', 'source_recheck':False}
            print(f'注意：{field} 采用 C3 冻结宽表，原始数据表缺失，不能独立核对来源。')
            continue
        target = _mean_sdc(s,path) if field=='mean_sdc' else binding[0]
        original = target.reindex(d.index)
        valid = np.isclose(v.to_numpy(),original.to_numpy(),rtol=1e-7,atol=1e-8,equal_nan=True)
        s.require(valid.all(),f'C3 的 {field} 与来源 {path} 有 {int((~valid).sum())} 人不一致')
        detail[field] = {'source':str(path),'sha256':s.sha(path),'source_recheck':True,
                         'n_finite':int(v.notna().sum())}
    s.dumpj(out/'c3_covariate_audit.json',detail)
    return cov


def _c3_folds(s,d):
    return _folds(s,s.SAS/FOLD_DIR/'fold_assignments.csv',d.index,is_c3=True)


def load_c3_cv(s, out):
    """Original month-specific patient lists and 13 original features, with all 12 covariates."""
    out = Path(out)
    out.mkdir(parents=True,exist_ok=True)
    upstream = importlib.import_module('09_cv_mean_sdc').get_upstream()
    features = [str(f).lower() for f in upstream['04'].feature_cols]
    s.require(len(features)==len(set(features))==13,'上游 04 的候选清单必须含 13 项')
    with cst_binding(s,out) as binding:
        d = s.load_c3_clinical(s.ROOT,s.REF,s.m).sort_index()
        cov = _clinical_audit(s,d,out,binding)
    s.require([*upstream['06'].clinical_candidate_covariates,CST,'mean_fdc','mean_sdc']==cov,
              'C3 06 的基础变量与 15e 清单不一致')
    manifest = s.SAS/FOLD_DIR/'run_manifest.json'
    old = s.readj(manifest) if manifest.is_file() else {}
    frames,counts = {},[]
    for t in TAGS:
        y = t+'_mrs'
        previous = old.get('inputs',{}).get(t,{})
        path = s.PROJECT/f'tableone_outputs/s156/FDNT_absFDC_FisherZ_4S156_s156_{t}.csv'
        if not path.is_file() and previous.get('fdnt_path'):
            path = Path(previous['fdnt_path'])
        table = _c3_table(s,path,fdnt=True)
        upstream['06'].require_columns(table,features+['mean_fdc'],str(path))
        fd = table[features+['mean_fdc']].apply(pd.to_numeric,errors='coerce').replace([np.inf,-np.inf],np.nan)
        ix = fd.index.intersection(d.index,sort=False)
        s.require(len(ix)>0 and d.index[d[y].notna()].isin(ix).all(),f'{t} C3 随访名单不匹配')
        s.require(np.allclose(fd.loc[ix,'mean_fdc'],d.loc[ix,'mean_fdc'],rtol=1e-7,atol=1e-7,equal_nan=True),
                  f'{t} C3 mean_fdc 与原特征表不符')
        frame = d.loc[ix,[*cov,y]].join(fd.loc[ix,features],validate='one_to_one')
        n11 = int(frame[[y,*cov[:-1]]].notna().all(axis=1).sum())
        n12 = int(frame[[y,*cov]].notna().all(axis=1).sum())
        old_n = previous.get('n_complete_outcome_and_covariates')
        if old_n is not None:
            s.require(n11==int(old_n),f'{t} C3 原 11 项完整人数与历史不符：{n11} vs {old_n}')
        s.require(frame.dropna(subset=[y,*cov]).mean_sdc.nunique()>1,
                  f'{t} C3 平均 SDC 在当前分析人群中无变异')
        counts.append(dict(month=t,n_fdnt=len(fd),n_joined=len(ix),n_complete11=n11,
                           n_complete12=n12,n_lost_sdc=n11-n12,n_ref11=old_n,
                           fdnt_path=str(path),fdnt_sha256=s.sha(path)))
        # Match the prior SDC branch. Patients missing SDC must not contribute to train-only PCA.
        frames[t] = frame.loc[frame.mean_sdc.notna()].copy()
        frames[t].attrs={}
        print(t,'C3 原 11 项完整',n11,'加入 mean_sdc 后',n12,'减少',n11-n12)
    s.save(pd.DataFrame(counts),out/'c3_cv_input_counts.csv')
    return dict(d=d,cov=cov,folds=_c3_folds(s,d),frames=frames,features=features)


def _candidates(s,qc,data,out):
    """Use C3-only templates. Validate candidate-to-column mapping against observed C3 pairs."""
    folder = Path(qc['c3'])
    names = [f.lower() for f in importlib.import_module('09_cv_mean_sdc').get_upstream()['04'].feature_cols]
    locked = dict(zip(data['nine'],qc['c3_columns']))
    s.require(len(names)==len(set(names))==13 and set(locked).issubset(names),
              '上游 04 的 13 张候选与冻结九张清单不兼容')
    path = folder/'NT_receptor_matrix.csv'
    with path.open(encoding='utf-8-sig',newline='') as f:
        cols = [c.strip().lower() for c in next(csv.reader(f))]
    s.require(len(set(cols))==len(cols),f'递质矩阵含重复列名：{path}')
    table=s.csv(path)
    field=[c for c in ('roi','roi_id','roi_index','parcel','parcel_id','label') if c in table]
    s.require(len(field)==1,'C3 递质矩阵缺少唯一 ROI 标签')
    val=table.pop(field[0]).str.strip().str.replace(r'^roi[ _-]?','',case=False,regex=True)
    roi=pd.to_numeric(val,errors='raise')
    s.require(roi.is_unique and roi.isin(range(1,157)).all(),'模板 ROI 编号重复或超出 1–156')
    table.index=roi.astype(int)
    mf=folder/'receptor_manifest.csv'
    entries=s.csv(mf).fillna('').to_numpy() if mf.is_file() else []

    def token(value):
        return re.sub('[^0-9a-z]','',str(value).lower())

    def stem(value):
        last=re.split(r'[/\\]',str(value).strip().lower())[-1]
        return token(re.sub(r'\.(?:nii(?:\.gz)?|csv|tsv)$','',last))

    def match(key):
        if key in locked:
            return locked[key]
        allowed={token(key),token(key.split('_')[0])}
        direct={c for c in table if token(re.sub(r'^(fdc_)?abs_(nt_)?(fisherz_)?','',c)) in allowed}
        aliases={str(cell).strip().lower() for row in entries if any(stem(v)==token(key) for v in row)
                 for cell in row}
        proven=set(table).intersection(aliases)
        candidates=direct.intersection(proven) if direct and proven else direct.union(proven)
        s.require(len(candidates)==1,f'{key} 无唯一映射，表头匹配 {direct}，清单匹配 {proven}')
        return candidates.pop()

    cols=[match(key) for key in names]
    s.require(len(set(cols))==13,'多个递质候选映射到相同的分区列')
    mat=table.reindex(range(1,157))[cols].astype(float).replace([np.inf,-np.inf],np.nan).to_numpy()
    old=mat[:,[names.index(f) for f in data['nine']]]
    s.require(np.array_equal(old,data['pet'],equal_nan=True),'候选图中冻结九图模板发生变化')
    x=data['C3']['x']
    fit=np.full((len(x),len(names)),np.nan)
    for j,y in enumerate(mat.T):
        valid=np.isfinite(y)
        s.require(valid.sum()>=3 and np.ptp(y[valid])>0,f'{names[j]} 模板覆盖或方差不足')
        ok=np.isfinite(x)&valid[None,:]
        n=ok.sum(axis=1)
        def center(v):
            m=np.where(ok,v,0.).sum(1)/np.maximum(n,1)
            return np.where(ok,v-m[:,None],0.)
        cx,cy=center(x),center(y)
        den=np.linalg.norm(cx,axis=1)*np.linalg.norm(cy,axis=1)
        keep=(n>=3)&(den>0)
        r=np.divide((cx*cy).sum(1),den,out=np.full(len(n),np.nan),where=keep)
        fit[:,j]=np.arctanh(np.clip(r,-.999999,.999999))
    fit=pd.DataFrame(fit,index=data['C3']['d'].index,columns=names)
    rows=[]
    for t in TAGS:
        p=s.PROJECT/f'tableone_outputs/s156/FDNT_absFDC_FisherZ_4S156_s156_{t}.csv'
        tab=_c3_table(s,p,fdnt=True)
        missing=set(names)-set(tab)
        s.require(not missing,f'{p} 原始候选表缺少 {sorted(missing)}')
        s.require(tab.index.isin(fit.index).all(),f'{p} 出现冻结名单以外的 C3 ID')
        for j,key in enumerate(names):
            ref=pd.to_numeric(tab[key],errors='raise').to_numpy(float)
            current=fit.loc[tab.index,key].to_numpy(float)
            joint=np.isfinite(ref)&np.isfinite(current)
            err=np.abs(ref[joint]-current[joint])
            rows.append(dict(month=t,feature=key,source_column=cols[j],n_roi=int(np.isfinite(mat[:,j]).sum()),
                             n=len(tab),n_common=int(joint.sum()),n_old_missing=int((~np.isfinite(ref)).sum()),
                             n_recomputed_missing=int((~np.isfinite(current)).sum()),
                             n_lost=int((np.isfinite(ref)&~np.isfinite(current)).sum()),
                             max_abs_z_error=np.max(err) if err.size else np.nan))
    check=pd.DataFrame(rows)
    s.save(check,out/'c3_13_template_audit.csv')
    s.require(check.groupby('feature').n_common.sum().gt(0).all() and check.n_lost.sum()==0 and
              check.max_abs_z_error.max()<=1e-5,'13 张候选等权回算未通过，请核对 c3_13_template_audit.csv')
    print('13 张 C3 候选在原有效记录上核对成功，Fisher Z 最大绝对误差',check.max_abs_z_error.max())
    data.update(pet=mat,features=names)


def load(s,run,out,all13=False):
    """Reproduce original scores and clinical models before the independent 4S156 branches."""
    Path(out).mkdir(parents=True,exist_ok=True)
    with cst_binding(s,out) as binding:
        return _load(s,run,out,all13,binding)


def _load(s,run,out,all13,binding):
    run,out=Path(run),Path(out)
    cfg=s.readj(run/'run_manifest.json')
    qc=s.readj(run/'spatial_qc.json')
    s.require(cfg.get('status')=='complete' and cfg['covariates']==s.m.COV,'请指定已成功的 15e 结果目录')
    s.check_hashes([s.REF/'analysis_manifest.json',s.REF/'pc1_mrs_ordinal.csv'],cfg,qc)
    data={}
    for tag in ('C3','GB2'):
        folder=out/tag
        folder.mkdir(parents=True,exist_ok=True)
        a=SimpleNamespace(cohort=tag)
        old=s.cohort_data(a,run,folder)
        s.clinical_model(a,old,run,folder)
        cov=list(old['cov'])
        d=old['d'][cov+[t+'_mrs' for t in TAGS]].copy()
        x=old['x']
        if tag=='C3':
            roster=s.byid(run/'C3_locked_scores_check.csv').index.sort_values()
            s.require(d.index.isin(roster).all(),'C3 临床样本不在原冻结名单内')
            if not d.index.equals(roster):
                full=s.load_c3_clinical(s.ROOT,s.REF,s.m).sort_index()
                d=full.reindex(roster)[cov+[t+'_mrs' for t in TAGS]].copy()
                x=s.fdc_table(Path(qc['c3'])/'FDC_SIGNED_ROI_mean_4S156.csv',d.index)
                keep=d[cov].notna().all(axis=1)&d[[t+'_mrs' for t in TAGS]].notna().any(axis=1)
                s.require(d.index[keep].equals(old['d'].index),'恢复 C3 全 PCA 名单改变了原模型人群')
            _clinical_audit(s,d,folder,binding)
            folds=_c3_folds(s,d)
            data.update(pet=old['pet'],features=list(old['nine']),nine=list(old['nine']))
            print('C3 全 PCA 名单',len(d),'旧折号患者数',folds.id.nunique())
        else:
            s.require(len(set(cov))==len(cov)==14 and cov==list(s.m.C3_COV)+['hgrade','group'],
                      '金桥要求 14 项协变量，含分类 hgrade 和 group')
            s.require(np.array_equal(old['pet'],data['pet'],equal_nan=True) and old['nine']==data['nine'],
                      '两个队列的 C3 模板或顺序不一致')
            folds=_folds(s,run/'fold_assignments.csv',d.index,is_c3=False,
                         sha=cfg.get('shared_folds_sha256'))
        d.attrs={}
        data[tag]=dict(d=d,x=x,cov=cov,folds=folds)
        s.save(folds,folder/'fold_assignments.csv')
        print(tag,'用于校正的协变量',cov,'分折患者数',folds.id.nunique())
    if all13:
        _candidates(s,qc,data,out)
    return data
