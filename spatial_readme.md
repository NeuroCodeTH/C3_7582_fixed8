# 4S156 空间投射与空模型

`project` 对八张 PET 图谱的共同有效脑区做空间 Z 标准化，按已冻结的 C3 ABS PC1 载荷加权。沿用原 4S156 投射约定，将加权图反向后再次做空间 Z 标准化。图谱方向由 C3 冻结公式及历史投射约定决定。较高 mRS 的关联方向以临床回归结果为准。输出包含经过逐区核验的 CSV、MNI152NLin6Asym 1 mm NIfTI 和来源清单。

`null` 使用原 16a 联合空间随机化。双侧皮层使用联动旋转，非皮层使用联合 Moran 谱随机化，过小层维持原样。每次随机化将八张原始 PET 模板同步生成替代图谱，并用冻结公式计算每名患者的 PC1 及与替代投射图的空间相似性。保留原始全脑等权 ABS FDC–NT Pearson Fisher Z 特征、原 C3 分时点完整病例及 12 项协变量。运行前逐人逐图核对可观测 Fisher Z、冻结 PC1 和可选的原模型 LRT。

每个随访对基础模型加 PC1 以及基础模型加投射图相似性分别计算似然比统计量。空间 P 值为 `(1 + 超过或等于实际统计量的次数) / (1 + 随机次数)`，并报告六项 Holm 和共享随机图的六项 maxT 校正。空模型的推断以已选八张图谱和冻结 C3 公式为条件。随机种子、依赖文件指纹、分层随机化说明及 Moran I 诊断随结果保存。

原 `15e_gb2_14cov.py`、经原 Analysis17 验证的 `16a_fdc_spatial_null_4S156.py` 和患者输入沿用服务器版本。入口会在 `PROJECT/C3_CV` 和 `PROJECT/C3_CV/tran_17` 查找空间引擎，可用 `--script16` 和 `--legacy-15e` 显式指定文件。包内包含原标准 4S156 标签 NIfTI、标签 TSV 和 PET 列名映射。PET 和 C3 有符号 FDC 分区均值默认读取 `PROJECT/C3/FDC_NT_ABS_POS_NEG/4S156/`，可用 `--templates`、`--fdc-roi` 指向核实的输入。

```bash
python -Bu spatial_fixed8.py project --project-root "$root" \
  --formula "$out/full_pca/frozen8_formula.csv" --out-dir "$out/spatial_projection"
python -Bu spatial_fixed8.py null --project-root "$root" \
  --formula "$out/full_pca/frozen8_formula.csv" \
  --model-inputs "$out/full_pca/spatial_inputs.csv" \
  --observed-effects "$out/full_pca/pc1_mrs_ordinal.csv" \
  --projection-map "$out/spatial_projection/frozen_risk_map_4S156.csv" \
  --out-dir "$out/spatial_null" --permutations 9999 --jobs 8
```

可在 `null` 命令中增加 `--audit` 仅做输入和观测结果核对。相同输入、种子和版本下，重复运行会复用已完成的置换检查点。将 `--permutations` 临时改为 `99` 可检查流程，结果保存在 `perm_99`。正式结果在 `perm_9999`。

## 可选的 GB2 医院固定效应空间检验

`spatial_gb2.py` 读取已成功完成的 GB2 验证清单、逐人冻结 PC1 和各随访回归表。每次重建与 GB2 主验证相同的临床匹配、医院固定效应设计、完整病例和完全分离医院的处理。程序逐人逐图谱核对 GB2 原始 ABS Fisher Z 使用的配对脑区数及 125 区最低要求，并要求复现原 GB2 样本量、冻结评分、有效模型设计和观测 LRT。投射图相似性使用融合图自己的共同有效脑区，最小配对区数单独报告。此检验使用原 C3 八图谱冻结公式，GB2 不重新拟合 PCA。

```bash
python -Bu spatial_gb2.py --project-root "$root" \
  --formula "$out/full_pca/frozen8_formula.csv" --validation-dir "$out/gb2" \
  --projection-map "$out/spatial_projection/frozen_risk_map_4S156.csv" \
  --out-dir "$out/spatial_gb2" --permutations 9999 --jobs 8
```

`--audit` 用于验证真实输入与主验证的一致性，不进行置换。GB2 原始有符号 ROI 均值默认从已验证 Fisher Z 表的同目录读取，位置有变化时用 `--fdc-roi` 指定。若创建 GB2 验证时使用了其他临床工作表或 ID 列，应传入相同的 `--clinical-sheet` 或 `--clinical-id-col`。采用医院固定效应后，医院与 `group` 的可估计性按主验证处理。
