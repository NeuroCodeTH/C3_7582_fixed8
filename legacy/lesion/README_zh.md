# C3 二分类病灶叠加与组间比较

脚本将这次 FDC–NT 的 K=2 分组表与 `/data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm/` 下的 `<ID>_Lesion2MNI1mmNL.nii.gz` 按被试 ID 对齐。组标记沿用 K=2 分组表的 `1` 和 `2`，组内叠加图与组间差异图共用网格和样本。

## 远端运行

将 ZIP 上传到有写权限的目录，进入该目录并解压。推荐使用 `r2sn` 环境。需要 Python 3.9+、NumPy、pandas 1.4+、SciPy、nibabel、Matplotlib 3.5+。解压后请保留全部四个 `.py` 文件在同一目录。

```bash
conda activate r2sn
python -m zipfile -e C3_7582_Lesion_Group_Comparison_v2.zip C3_7582_Lesion_Group_Comparison_v2
cd C3_7582_Lesion_Group_Comparison_v2

base=/data02/linzhenzong/GB2/Pan-neuro/C3_CV/results_c3_7582/run_20261213_154153/FDNT_subtyping
ls -dt -- "$base"/run_*

# 将 run_实际时间戳 替换成需要出图的那次分型结果目录
subtype_run="$base/run_实际时间戳"

python -Bu run_c3_lesion_group_comparison.py --subtyping-run "$subtype_run" --check-only
python -Bu run_c3_lesion_group_comparison.py --subtyping-run "$subtype_run"
```

`--subtyping-run` 读取 `subtyping_manifest.json`，当主选 K=2 时使用主目录的 `cluster_membership.csv`，否则使用 `alternatives/k_02/cluster_membership.csv`。如缺少该备选文件，可用此前分型脚本的 `--compare-k 2` 导出 K=2 方案。已知正确名册路径时，可以直接使用 `--cluster-csv`。

```bash
python -Bu run_c3_lesion_group_comparison.py \
  --cluster-csv /实际路径/cluster_membership.csv \
  --lesion-dir /data02/linzhenzong/c3/C3_aftercheck/LesionMNI1mm
```

预检查核对 ID 和文件名。正式运行逐个读取掩膜，保留背景 0，将所有有限的非零值统一为 1。二值化在内存中完成，原始 NIfTI 保持原样。若旧命令带有 `--threshold 0.5`，请去掉该选项以启用默认的非零二值化。

同一 MNI 空间下，尺寸、体素间距、轴方向或仿射不同的掩膜按 NIfTI 世界坐标最近邻重采样到共同网格，随后参与叠加。默认网格取名册中第一个通过读取和非空检查的掩膜。可以用 `--reference-nifti` 固定为该队列配准用的全脑 MNI 模板。脚本根据文件标注的空间坐标对齐，前提是所有掩膜已经配准到同一 MNI 模板，且各文件包含完整病灶。可选 `--grid-policy strict` 要求输入直接匹配参考网格。

默认会在保存质控记录后停止的情况包括掩膜缺失、重复、不可读、含 NaN 或 Inf、原始掩膜为空或对齐后无可用病灶。部分病灶落在参考视野外时，脚本记录病灶中心超出范围的数量，并叠加视野内部分。若出现这类病例，优先核对参考网格的全脑覆盖。确认要排除无法使用的病例时，正式命令可加 `--allow-missing-masks`，比例分母会使用每组实际保留人数。

默认输出到该分型结果目录下的 `lesion_k02/check_*` 或 `lesion_k02/run_*`。直接指定 CSV 时，默认以 CSV 所在目录为起点。目录不可写时用 `--out-dir /有写权限的目录/新建结果目录` 指定一个尚不存在的目录。`--background /实际路径/MNI_T1_1mm.nii.gz` 可叠加同一 MNI 坐标系的 T1 底图，省略时显示实际病灶覆盖轮廓。`--cut-z -20 0 20 40 60` 可指定轴位切片的 MNI z 坐标（mm）。

## 输出

| 文件 | 内容 |
|---|---|
| `run_manifest.json` | 运行状态、分组表路径与校验摘要、输入参数、两组人数和校正后显著体素数 |
| `group_summary.csv`、`lesion_qc.csv` | 两组纳入、排除和重采样人数。逐人记录 `grid_action`、对齐前后病灶体素数与体积，以及 `outside_reference_voxels` |
| `lesion_overlap_groups.png` / `.pdf` | 两组病灶比例图，使用相同色标 |
| `lesion_group_difference.png` / `.pdf` | 原始比例差、BH FDR 与 Holm FWER 校正后体素的比例差，位于同一张图 |
| `lesion_group_difference_volume_adjusted.png` / `.pdf` | 按病灶体积分层后的差异图，有重叠体积层且存在主分析体素时输出 |
| `maps/group{1,2}_lesion_count.nii.gz` | 各体素的组内病灶人数，可用于核对叠加结果 |
| `maps/group{1,2}_lesion_prevalence_pct.nii.gz` | 组内病灶人数除以该组纳入人数后乘 100 |
| `maps/fisher_diff_group2_minus_group1_pp.nii.gz` | 第 2 组减第 1 组，单位为百分点 |
| `maps/fisher_p_raw.nii.gz`、`fisher_q_bh.nii.gz`、`fisher_p_holm.nii.gz` | 原始 P、BH 校正值、Holm 校正值，未检验位置用 NaN |
| `maps/fisher_diff_significant_q_bh_pp.nii.gz`、`fisher_diff_significant_p_holm_pp.nii.gz` | 保留校正后达到阈值的比例差，其余体素用 NaN，可叠加到同空间 T1 上 |
| `maps/fisher_test_mask.nii.gz` | 主分析检验范围，1 表示该体素纳入检验 |
| `volume_strata.csv`、`maps/cmh_volume_*.nii.gz` | 体积分层人数、体积范围与重叠情况，以及分层差值和检验图 |

## 统计口径

- 差值统一为第 2 组的病灶比例减第 1 组。差值 `+12` 表示第 2 组的病灶比例高 12 个百分点。图中红色表示第 2 组更高，蓝色表示第 1 组更高。
- 主分析在两组合计至少 20 例病灶且至少 20 例未受累的体素上，用双侧 Fisher 精确检验比较病灶比例。每个分析的检验范围内分别计算 BH FDR 和 Holm FWER 校正，默认绘制校正值 ≤ 0.05 的体素。主分析原始比例差覆盖整个网格。
- 病灶体积敏感性分析用两组合并后、重采样前的病灶体积十分位分层，保留原始体积并列值。仅使用两组均有被试的体积层，进行 Cochran–Mantel–Haenszel（CMH）检验。调整后的差值是各重叠层组间比例差按该层合计人数加权后的平均值。只有方差为正且合并期望频数满足条件的体素进行 CMH 检验。`volume_strata.csv` 与运行清单记录覆盖情况。可用 `--volume-strata 0` 跳过此步骤。
- 分型使用的 FDC–NT 特征来自病灶相关数据。组间差异图用于描述这两个亚型的空间特征。独立队列验证需要将分型规则应用到独立数据后另行检验。

脚本一次读取一个病灶掩膜。体积分层的临时稀疏缓存每个病灶阳性体素占 4 字节，正常退出时自动清除。切片底图的显示处理只用于 PNG/PDF，NIfTI 结果使用病灶参考网格。
