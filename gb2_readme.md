# GB2 冻结 PC1 验证

在 C3 产生全样本、合并三个随访的 4S156 ABS 八图谱公式后，先审计 GB2 输入，再运行三个时点的结局模型。

```bash
python -Bu gb2_validate.py --project-root "$root" --formula "$formula" --out-dir "$out/gb2" --check-only
python -Bu gb2_validate.py --project-root "$root" --formula "$formula" --out-dir "$out/gb2"
```

`--formula` 读取 C3 冻结的特征顺序、按 Fisher Z 表示的每图谱系数及截距。GB2 使用历史 4S156 ABS Fisher Z 和原规则的每图谱至少 125 个有效脑区。代码逐图谱核对 C3 和 GB2 的 PET 模板值并应用同一个线性公式，PC1 以一个 C3 发现队列标准差计量。

默认读取 `GB2/GB_FDC_NT_ABS_POS_NEG/4S156/` 的 ABS Fisher Z、ROI 覆盖及 PET 表，`C3/FDC_NT_ABS_POS_NEG/4S156/NT_receptor_matrix.csv`，`GB2/GB2_selected_afterthrombolysis_CST.xlsx`，`GB2/ABS_EXTERNAL_NONZERO_V1/prepared/4S156/01_merged.csv` 的历史平均 FDC 和资格名册，以及 `GB2/GB2_SDC_4S156/mean_SDC.csv`。路径移动后可分别指定 `--fisher-z`、`--roi-counts`、`--c3-pet`、`--gb-pet`、`--clinical`、`--mean-fdc`、`--mean-sdc` 和 `--roster`。`--mean-fdc` 若输入另一张已核对的患者平均 FDC 表，可同时传入持有历史资格 ID 的 `--roster`。

三个时间点分别拟合相同完整病例的基础模型和基础模型加 PC1。保留九项原临床参数、CST、平均 FDC、平均 SDC 和治疗组信息，用分类医院固定效应替代医院层级。医院优先取经核对的 `脱敏中心编码` 等 Cxxx 列，并与受试者名的 Cxxx 前缀校验。无明确编码列时，从已验证格式的受试者名提取。若同一医院全部属于同一治疗组，治疗组信息由医院固定效应吸收，样本仍要求治疗组字段完整。此时在 `group_status` 标为 `absorbed_by_hospital_fixed_effects`。存在院内治疗组变异时，两项分类变量共同进入模型。

若某医院在某个随访的完整病例全部位于 mRS 分布的最低或最高类别，该医院的固定效应会完全分离。程序从该时点的两个嵌套模型中同时剔除这些医院，并在 `separated_hospital_codes`、`n_excluded_exactly_separated_hospital` 和 `n_eligible_estimable` 留下审计记录。

`gb2_sample_audit.csv` 记录三个时点的样本数、医院数、mRS 等级和实际设计。`gb2_pc1_mrs_ordinal.csv` 保存每一个 C3 PC1 标准差对应的调整后 OR、95% Wald CI、嵌套似然比检验、ΔAIC 及分别跨三个时点的 Holm 校正。`gb2_pc1_scores.csv` 和 `gb2_validation_manifest.json` 保存外部评分和输入审计。
