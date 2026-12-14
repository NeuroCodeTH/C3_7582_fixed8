# C3 扩展队列 FDC–NT 与 SDC–NT 互补预后分析

## 运行

上传 `C3_7582_FDC_SDC_incremental.zip`。在能运行上一套 C3 脚本的 `r2sn` 环境中执行。

```bash
conda activate r2sn
python -m zipfile -e C3_7582_FDC_SDC_incremental.zip c3_fdc_sdc_incremental
cd c3_fdc_sdc_incremental

root=/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153
out="$root/fdc_sdc_incremental/run_$(date +%Y%m%d_%H%M%S)"
python -Bu 35_run_c3_fdc_sdc_incremental.py --out-dir "$out" --check-only
python -Bu 35_run_c3_fdc_sdc_incremental.py --out-dir "$out" --jobs 4
```

默认使用 `run_20261213_154153` 已锁定的 C3 临床、CST、随访特征和 20 轮五折分配。平均 SDC 来自该次全队列 PCA 的归档路径。只运行 C3 4S156。入口可独立运行 `--panel fixed9` 或 `--panel all13`。需要先快速检查真实拟合时，选择新输出目录并加 `--repeats 1 --bootstrap 0`。继续正式运算时使用原目录和原参数加 `--resume`，复用已写入的折检查点。

入口启动后即创建 `preflight_*/pipeline_status.json` 或 `audit_*/pipeline_status.json`，并在终端打印完整路径。正式拟合开始后，各方案先写 `sample_counts.csv`、`run_manifest.json` 和 `progress.json`。`progress.json` 记录三时点已写入的折数，正式阶段每个方案共 300 个折任务。每个方案跑完后，可先读取该子目录的 `incremental_prediction.csv`。根目录的同名表在入口汇总两方案时写出。

```bash
find "$out" -maxdepth 3 \( -name pipeline_status.json -o -name progress.json -o -name incremental_prediction.csv \) -print
```

## 四个模型

共同基础项为 9 项临床协变量、重算 CST、mean FDC 和 mean SDC。

| 模型 | 特征 |
|---|---|
| BASE | 共同基础项 |
| FDC | 共同基础项 + FDC–NT PC1 |
| SDC | 共同基础项 + SDC–NT PC1 |
| JOINT | 共同基础项 + FDC–NT PC1 + SDC–NT PC1 |

`fixed9` 使用历史九图谱。`all13` 使用筛选前的全部 13 张图谱，包括 D1、D2、DAT、VAChT。每个方案内的 FDC 和 SDC 使用同一组递质，分别在配对完整训练患者上拟合标准化和 PCA，留出患者沿用本折参数。四个模型共享该方案、该时点的病例和折号。两个方案默认分别保留各自的完整病例。若要直接比较九图谱和 13 图谱的增益，加 `--common-13-sample`，使两个方案使用 13 图谱共同完整病例。

## SDC 输入

默认读取 `C3/C3_SDC_NT/4S156/SDC_NT_FisherZ_4S156.csv`。预检会记录实际列名。若 13 图谱缺少列，且同目录存在 `SDC_mean_matrix_4S156.csv` 与 `NT_receptor_matrix_4S156.csv`，脚本会按 4S156 ROI 标签计算 Pearson Fisher Z 并核对与现有分数的重叠。核验通过后才使用补算值。需要指定其他来源时，用 `--sdc-nt-csv` 或成对给出 `--sdc-roi-csv` 和 `--pet-roi-csv`。若只具备可验证的九图数据，九图阶段仍可完成，13 图阶段的输入缺口记录在审计 JSON 中。

## 读结果

- `incremental_prediction.csv` 的主要对比是 `gain_add_FDC_to_SDC`，即 `loss_SDC − loss_JOINT`。正值表示加入 FDC–NT 后折外 log-loss 下降。点估计先在每名患者内跨轮平均，再按患者配对 bootstrap 得到逐时点 95% 区间。区间以现有折拟合为条件。对比所需的折外预测不齐时对应总体估计留空。
- 同表的 `gain_add_SDC_to_FDC` 衡量反方向增益。两个方向均有明确折外改善时，可以报告 FDC–NT 与 SDC–NT 在该结局及模型设置下具有互补预测价值。
- 每个方案的 `conditional_associations.csv` 报告同一批完整病例上联合模型的条件 OR、95% Wald 区间、嵌套 LRT 和 ΔAIC。六项 LRT 各方案内做 Holm 校正。这些是样本内条件关联，折外增益是预后预测的主要证据。
- `oof_score_correlations.csv` 汇总各留出折两个 PC1 的 Pearson 和 Spearman 相关。`sample_counts.csv` 逐随访列出配对建模人数和新增人数。`fold_diagnostics.csv` 与 `oof_predictions.csv` 记录拟合与预测覆盖细节。

可报告的结论是 FDC–NT 在给定 SDC–NT 和基础协变量时是否增加预测信息，以及两种表示是否互补。统计独立性需要另外定义和检验。
