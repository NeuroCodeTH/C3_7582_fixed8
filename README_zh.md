# C3 扩展队列固定八图谱分析

固定面板为 **5-HT1A、5-HT1B、5-HT2A、5-HT6、5-HTT、α4β2、GABA-A/BZ、mGluR5**。八张图谱均在三随访共 39 项单图谱检验统一 Bonferroni 校正后，至少一个时点达到 *P* ≤ 0.05。`selection_bonferroni39.csv` 记录选择依据。其数值采用提供的结果截图显示精度，其中的舍入不影响八图谱选择。程序在拟合前按原始 *P* 值重新核对面板。

7,582 是 C3 临床名册规模。主分析使用原随访名册中的可分析患者，原运行的三个随访分别有 7,490、7,358、7,128 人。PCA 使用三个随访名册合并去重后的八图谱完整病例。主分析及各对比报告实际样本量。原始影像指标为 4S156 ABS FDC–NT Fisher Z。

## 在服务器运行

将 `C3_7582_fixed8.zip` 上传到原服务器，在文件所在目录依次运行。

```bash
conda activate r2sn
python -m zipfile -e C3_7582_fixed8.zip .
cd C3_7582_fixed8

root=/data02/linzhenzong/GB2/Pan-neuro
run="$root/C3_CV/results_c3_7582/run_20261213_154153"
out="$root/C3_CV/results_c3_7582/fixed8_$(date +%Y%m%d_%H%M%S)"

python -Bu run_fixed8.py --project-root "$root" --source-run "$run" --out-dir "$out" --dry-run
python -Bu run_fixed8.py --project-root "$root" --source-run "$run" --out-dir "$out" --check-only
python -Bu run_fixed8.py --project-root "$root" --source-run "$run" --out-dir "$out" --jobs 8
```

预检执行无需新产物的阶段。需要冻结公式、分群结果或投射图的阶段会在预检报告中显示 `deferred`，并在正式顺序运行到该阶段时检查。正式运行时每一阶段成功后自动执行下一阶段。运行状态在 `pipeline_status.json`，各阶段日志在 `logs/`。失败后处理日志中指明的问题，对同一目录、同一参数追加 `--resume`。空间置换与增量 CV 会复用兼容的断点，其余失败阶段的产物保存在 `previous_attempts/` 后再重跑。保持 `out` 变量为原来的目录。

可以把任一命令中的阶段限制为一个或多个名称。拟合已有公式的下游阶段时使用同一 `out`，原成功阶段可以跳过。

```bash
python -Bu run_fixed8.py --project-root "$root" --source-run "$run" --out-dir "$out" \
  --stage full_pca --stage directions --stage modalities --stage atlases --resume
```

如原数据位置变动，将参数写入 JSON。键为下面的阶段名，值为该子脚本的参数列表。正式运行和续跑使用同一配置。可以用各子脚本的 `--help` 查看可用参数。

```json
{
  "modalities": ["--lesion-fisher-z", "/path/04_lesion_NT_Z_matrix.csv"],
  "gb2": ["--clinical", "/path/GB2_selected_afterthrombolysis_CST.xlsx"],
  "lesion": ["--lesion-dir", "/path/LesionMNI1mm"],
  "spatial_null": ["--script16", "/path/16a_fdc_spatial_null_4S156.py"]
}
```

## 阶段与结果

| 阶段 | 分析 | 主要产物 |
|---|---|---|
| `full_pca` | 用标准化的八个 ABS Fisher Z 特征拟合共同 PC1。方向由载荷与等正权向量的夹角确定。逐随访拟合 C3 有序 Logistic 回归，完整病例入模。 | `frozen8_formula.csv`、`pca_summary.csv`、`pc1_mrs_ordinal.csv`、`analysis_counts.csv` |
| `directions` | ABS、POS、NEG 在同一批八图谱完整者上各自拟合 PC1。每个随访的三个模型使用同一批患者和同一基础模型。 | `pc1_mrs_ordinal.csv`、`analysis_counts.csv`、森林图 |
| `modalities` | 在三种模态均具有八张图谱的共同样本中，比较 FDC–NT、SDC–NT、病灶–NT PC1。 | 同上 |
| `atlases` | 在三个分区尺度均有八张图谱的共同样本中，比较 4S156、4S256、4S356 ABS PC1。各模型使用对应分区的平均 FDC、平均 SDC。 | 同上 |
| `gb2` | 将 C3 冻结的截距、权重和尺度直接用于 GB2 原始 4S156 ABS 特征，并分别验证三个随访。 | `gb2_pc1_mrs_ordinal.csv`、`gb2_sample_audit.csv` |
| `cluster` | C3 八维特征用 K-means 比较 K=2–6，按轮廓系数和最小组比例选择 K。K=2 时比较两组在三个随访的 mRS 分布和调整后 OR。 | `subtyping_manifest.json`、聚类指标、成员表、mRS 回归 |
| `lesion` | K=2 时检验两组病灶分布，包括差异图和按病灶体积分层的体素比较。默认分析合并分群名册，可通过 `--cohort m3` 指定 3 个月入模子样本。 | NIfTI、空间差异图、统计表、组别与掩膜匹配审计 |
| `spatial_projection` | 将固定八图谱 PC1 权重投射到 4S156 标准分区，输出原始组合和按既有方向定义的风险图。 | `frozen_risk_map_4S156.csv/.nii.gz`、投射审计 |
| `spatial_null` | 使用原 16a 的空间联合随机化，检验 C3 三个随访中的 PC1 和投射图相似性增量效应，默认 9,999 次置换。 | `perm_9999/spatial_results.csv`、空分布、质控和断点 |
| `incremental` | 固定八图谱的 FDC/SDC 有序回归增量比较，默认 20 轮五折。使用原患者级分折，每折在训练集重新拟合 PCA，并在同一留出名单比较基础、FDC、SDC 和联合模型。全样本另输出条件关联。 | `fixed8/` 中的配对折外预测、增量表现、条件模型和断点 |
| `spatial_gb2`（可选） | 在正式 GB2 验证对应的医院固定效应模型和同一批患者上，附加固定 PC1 及风险图的空间置换检验。可在总命令加入 `--include-gb2-spatial`。 | GB2 空间检验汇总、空分布与观测复现审计 |

主分析调整性别、年龄、入院 NIHSS、卒中前 mRS、既往卒中、高血压、糖尿病、血脂异常、对数病灶体积、CST 负荷、平均 FDC 和平均 SDC。三个 C3 对比在各自的九个 PC1 检验内进行 Holm 校正。主 PC1 和 GB2 验证分别在各自三个随访内进行 Holm 校正，Wald 和 LRT 分别校正。增量 CV 的八图谱面板已由 C3 全队列发现结果确定，折外结果按固定面板解释。GB2 是独立外部验证。

GB2 使用经核验的 `Cxxx` 医院分类固定效应，原 `hgrade` 层级项移除。保存医院与患者 ID 的匹配审计。治疗组如果在每家医院内恒定，会被医院固定效应吸收。若有院内治疗组差异且可估计，模型会保留治疗组项。医院固定效应出现完全分离时，两个配对模型使用相同的可估计样本，并在审计中记录影响的中心及人数。

## 输入与复核

服务器须能读取原 C3 临床快照、基线 SAS、各方向 FDC、各尺度 FDC/SDC、病灶 Fisher Z、C3 病灶掩膜及 GB2 原分析资料。旧项目的 `15e_gb2_14cov.py`、经校验的 `16a_fdc_spatial_null_4S156.py` 和原 4S156 患者分区 FDC 矩阵仍是正式空间置换的输入。代码包附带原模型读取器、既有比较算法和标准 4S156 标签 NIfTI。`gb2_readme.md` 和 `spatial_readme.md` 说明了相应输入覆盖及核验。

`full_pca/spatial_inputs.csv`、PC1 分数、聚类成员和折外预测包含患者级数据，保存在授权服务器输出目录内。汇报可使用分析人数表、OR 表、空间统计汇总和图件。
