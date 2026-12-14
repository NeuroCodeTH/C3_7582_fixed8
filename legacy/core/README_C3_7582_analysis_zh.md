# C3 扩展队列重跑

将 `C3_7582_analysis.zip` 上传到服务器。使用既往 `r2sn` 环境，所需 Python 包为 NumPy、pandas、SciPy、statsmodels、scikit-learn 和 matplotlib。

```bash
conda activate r2sn
python -m zipfile -e C3_7582_analysis.zip c3_7582_analysis
cd c3_7582_analysis

root=/data02/linzhenzong/GB2/Pan-neuro
run="$root/C3_CV/results_c3_7582/run_$(date +%Y%m%d_%H%M%S)"

python -u 34_run_c3_7582_analysis.py --run-dir "$run" --check-only
python -u 34_run_c3_7582_analysis.py --run-dir "$run" --jobs 4
```

## 分析步骤

| 阶段 | 拟合与校正 | 主要输出 |
|---|---|---|
| `cv` | 全部 13 张候选递质图谱参加训练折筛选。20 轮患者级 5 折，每名患者的三个时间点共用折号。每个训练折独立筛选、标准化和拟合 PCA。基础项沿用历史 CV，包含 9 项临床参数、CST 和 mean FDC。 | `gain_by_timepoint.csv`、`gain_by_repeat.csv`、`oof_predictions.csv`、`fold_screening.csv`、`fold_pca.csv`、`nt_review/` |
| `full_pca` | 剔除 D1、D2、DAT、VAChT。用三个随访名册的并集去重，在九项完整的患者上拟合一套 4S156 ABS–NT PC1。估计其与 3、6、12 月 mRS 的有序逻辑回归，并输出九张图谱的单递质回归。 | `analysis_counts.csv`、`single_nt_ordinal.csv`、`pc1_mrs_ordinal.csv`、`frozen9_*.csv` |
| `directions` | 固定九图谱，比较 4S156 的 ABS、POS、NEG。 | `sample_counts.csv`、`pca_summary.csv`、`pc1_mrs_ordinal.csv`、森林图 |
| `modalities` | 固定九图谱，比较 4S156 的病灶–NT、SDC–NT 和 ABS-FDC–NT。 | `sample_counts.csv`、`pca_summary.csv`、`pc1_mrs_ordinal.csv`、森林图 |
| `atlases` | 默认比较 4S156、4S256、4S356 的 ABS-FDC–NT。 | `sample_counts.csv`、`pca_summary.csv`、`pc1_mrs_ordinal.csv`、森林图 |

整体 PCA 和三组对比沿用既往双均值校正，包括 9 项临床参数、CST、mean FDC 和 mean SDC。对比组内用九图谱完整患者的交集拟合各自 PC1，按时点对同一批完整病例估计效应。图谱比较中的 mean FDC 和 mean SDC 使用各自图谱的数值。

## 输入名册和预检

主入口已填入截图的新表路径。

```text
/data02/linzhenzong/GB2/Pan-neuro/C3/C3_clinical_cst_7582_20261213_123250_575247/C3_merged_clinical_lesion_add_CST_clinical_cst_recomputed_7582.csv
```

旧被试的临床建模字段沿用之前的两张临床表，新增被试取整合表中的临床字段。两组均使用新版 CST，病史沿用 `C3_CV/c3_bl_v1y_210714.sas7bdat`。入组总体预期为原 7,534 人加新增 48 人。默认三个随访文件来自 7,582 人项目的历史 4S156 ABS 特征归档。

```text
/data01/home/tanghui/hansen_receptors/code/4S156_3death/FDNT_absFDC_Hansen_correlation_results/fdnt_pipeline_runs/20260729_130231/tableone_outputs/s156/
```

检查 `<run>/preflight_*/new_subject_coverage.csv`。其中 `n_new_reference` 为匹配到的新增被试，`n_new_valid_mrs` 为结局有效人数，`n_new_core_complete` 为 CV 基础项完整人数，`n_new_model_complete` 为对应 PCA 或对比的完整病例数。某一时点或比较可因特征、结局或协变量缺失而少于 48 人。`inputs/input_manifest.json` 记录实际路径、哈希、字段来源和名册人数。方向、模态和图谱还分别报告每个特征来源的覆盖人数。

如果服务器归档位置不同，用 `--visit-root` 指向包含三份患者级 `FDNT_absFDC_FisherZ_4S156_s156_m3.csv`、`..._m6.csv`、`..._m12.csv` 的目录，或分别传 `--m3-fdnt`、`--m6-fdnt`、`--m12-fdnt`。若只有旧随访表，可同时传 `--full-abs-z` 与 `--full-mean-fdc` 补入新增者。脚本会先核对它们在重叠被试上的特征和均值，并按原随访的有效 mRS 与复发记录筛选；未知复发状态单独统计。`--full-mean-fdc` 接受含 `mean_fdc` 的患者级表或含 156 个标准 ROI 列的 ABS FDC 表。

若 `inputs/input_manifest.json` 显示新增者缺少随访 mRS，可提供经核实的患者级结局补充表，例如 `--outcome-csv /path/to/outcomes.csv --outcome-id ID --outcome-column m3_mrs=MRS_3M`。只补对应的缺失项。`--fdc-root`、`--sdc-root`、`--lesion-fisher-z` 可指定经过核对的比较矩阵。

## 结果保存和继续运行

`--run-dir` 下的 `cv/`、`full_pca/`、`directions/`、`modalities/` 和 `atlases/` 保存模型结果。后三个目录内按实际拟合时间建立子目录。`logs_*/pipeline_status.json` 记录各阶段退出状态，`logs_*/` 保存日志和新增被试覆盖表。

继续中断的 CV 时沿用原 `--run-dir` 和原输入参数。

```bash
python -u 34_run_c3_7582_analysis.py --run-dir "$run" --stage cv --resume-cv --jobs 4
python -u 34_run_c3_7582_analysis.py --run-dir "$run" --stage modalities
```

首次指定新临床表或修正随访输入时，用新的 `--run-dir` 保留原运行记录。
