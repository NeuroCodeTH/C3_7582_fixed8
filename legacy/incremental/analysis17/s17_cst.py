"""Map the recomputed C3 CST header to the archived cohort, without changing any input."""
from __future__ import annotations

import csv
import importlib
import os
import re
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd


def _find_cst(s, cfg):
    default = s.PROJECT / 'C3/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed.csv'
    p = Path(cfg.get('cst_path') or default)
    paths = [p] if p.is_absolute() else [s.ROOT/p, s.PROJECT/p, s.REF/p]
    source = next((x for x in paths+[default] if x.is_file()), None)
    if source is not None:
        s.require('recomputed' in source.name.lower(), 'C3 清单未指向重算 CST 文件')
    return source


def _resolve(s, path, cfg):
    """Select a 1:1 mapping covering all archived IDs. Never join by row order."""
    with path.open(encoding='utf-8-sig', newline='') as f:
        header = [v.strip().lower() or f'unnamed: {i}' for i,v in enumerate(next(csv.reader(f)))]
    s.require(len(header)==len(set(header)), f'CST 表含重复列名，无法无歧义地按 ID 合并：{path}')
    frame = pd.read_csv(path, names=header, header=0, dtype=str, encoding='utf-8-sig',low_memory=False)
    value = (os.environ.get('C3_CST_LOAD_COL') or cfg.get('cst_load_col') or 'cst_load(%)').strip().lower()
    s.require(value in frame, f'重算 CST 缺少 {value}。请核对百分数列。表头 {header}')
    fold_path = s.SAS/'results/sas_cv_recomputed_cst_r20/fold_assignments.csv'
    folds = pd.read_csv(fold_path,usecols=['repeat','id'],dtype={'id':str},encoding='utf-8-sig')
    normal = s.m._c3_regression()[0].normalize_id
    roster = pd.Index(normal(folds.loc[folds['repeat'].eq(1),'id']))
    s.require(len(roster)>0 and roster.is_unique and not roster.hasnans,'原 C3 第一轮折号 ID 无效')
    hint = os.environ.get('C3_CST_ID_COL','').strip().lower()
    declared = str(cfg.get('cst_id_col') or '').strip().lower()
    if hint:
        s.require(hint in header and hint!=value, f'C3_CST_ID_COL 列名不符，表头 {header}')
    candidates, diagnostics = {}, {}
    for name in ([hint] if hint else header):
        if name==value:
            continue
        try:
            ids = pd.Index(normal(frame[name]))
        except (ValueError, TypeError, OverflowError):
            continue
        overlap = int(roster.isin(ids).sum())
        looks_like_id = bool(re.search(r'id|code|subject|patient|编号|序号|受试|登记|unnamed',name,re.I))
        if overlap or looks_like_id:
            diagnostics[name] = dict(matched=overlap,missing=int(ids.isna().sum()),
                                     duplicates=int(ids.duplicated().sum()))
        if ids.hasnans or not ids.is_unique or overlap != len(roster):
            continue
        # An exported row counter is not evidence of patient identity.
        if not hint and (name.startswith('unnamed:') or name in ('index','row','rowid','row_id','序号') or
                         not looks_like_id):
            nums=np.sort(ids.astype('int64').to_numpy())
            if (np.array_equal(nums,np.arange(len(nums))) or np.array_equal(nums,np.arange(1,len(nums)+1))):
                continue
        candidates[name]=ids
    if not candidates:
        raise ValueError(f'CST 未找到唯一、无缺失且覆盖原 {len(roster)} 人的 ID 列。'
                         f'表头 {header}，匹配统计 {diagnostics}。确认后可设 C3_CST_ID_COL。')
    key=next((n for n in [hint,declared,'id','_merge_id','subject_id','patient_id','code_n']
              if n in candidates),next(iter(candidates)))
    if any(not ids.equals(candidates[key]) for ids in candidates.values()):
        raise ValueError(f'CST 有多个覆盖相同患者但逐行对应不同的 ID 列 {list(candidates)}。'
                         '未自动选择，请核实后设 C3_CST_ID_COL。')
    v=pd.to_numeric(frame[value], errors='raise').astype(float)
    s.require(not (v.notna() & ~v.between(0,100)).any(),'重算 CST 百分数超出 0 至 100 或非有限值')
    v.index=candidates[key]
    info=dict(source=str(path),sha256=s.sha(path),id_col=key,load_col=value,
              n_reference=len(roster),n_matched=int(roster.isin(v.index).sum()),
              n_nonmissing=int(v.reindex(roster).notna().sum()),equivalent_columns=list(candidates))
    print(f'C3 重算 CST：{path}\n  ID={key}，数值={value}，原折号匹配 '
          f'{info["n_matched"]}/{len(roster)}，非缺失 {info["n_nonmissing"]} 人。',flush=True)
    return v,info


@contextmanager
def cst_binding(s, out):
    """Use the same key in the original 16a fallback parser and the independent audit.

    16a builds its own ArgumentParser and parses an empty argument list. Scope
    these two defaults to the data-loading step, restoring the reader on exit.
    """
    cfg=s.readj(s.REF/'analysis_manifest.json')
    path=_find_cst(s,cfg)
    if path is None:
        if os.environ.get('C3_CST_ID_COL') or os.environ.get('C3_CST_LOAD_COL'):
            raise FileNotFoundError('已指定 CST 列名，但未找到重算 CST 文件')
        yield None
        return
    target,info=_resolve(s,path,cfg)
    reader=importlib.import_module('cv_inputs')
    original=reader.add_input_args
    def configure(parser):
        original(parser)
        parser.set_defaults(cst_id_col=info['id_col'],cst_load_col=info['load_col'])
    reader.add_input_args=configure
    try:
        yield target,info
        s.require(s.sha(path)==info['sha256'],'重算 CST 输入在读取期间发生改变')
        s.dumpj(Path(out)/'c3_cst_mapping.json',info)
    finally:
        reader.add_input_args=original
