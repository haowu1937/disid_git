# DisID 实验结果总表

本页是项目后续实验的统一记录。主表每行对应一次运行或一条历史汇总在一个评测集合上的测试结果。分数保留原始精度。训练阶段或评测范围不同的结果请按各自协议比较。原始汇总与日志见每行来源。

[推荐测试主表](#推荐测试主表) · [推荐运行详情](#推荐运行详情) · [Tokenizer 训练结果](#tokenizer-训练结果) · [配置索引](#配置索引) · [追加结果](#追加结果)

## 推荐测试主表

训练/预训、微调、评测三列均指推荐器的行为数据。候选列记录允许解码的目录或日志中的唯一 SID 数；“—”表示该字段没有报告或不适用。FHCKM 为 Food、Home、CDs、Kindle、Movies。DT 为 Disen-RQVAE，DS 为 tokenizer 域平衡采样。

| 记录 | 数据集 | 训练/预训 | 微调 | 评测 | 模型 / 变体 | 实现 / 协议 | 候选 | Recall@5 | Recall@10 | nDCG@5 | nDCG@10 | 来源 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| H001 | Amazon | Scientific | — | Scientific | RQVAE GRID T5 | Hao | — | — | 0.07107 | — | 0.04653 | [汇总](amazon_results.md#L5) |
| H002 | Amazon | Scientific | — | Scientific | RQVAE + TIGER | ours | — | — | 0.0768 | — | 0.0473 | [汇总](amazon_results.md#L6) |
| H003 | Amazon | Scientific | — | Scientific | Disen-RQVAE + TIGER | ours | — | — | 0.0862 | — | 0.0515 | [汇总](amazon_results.md#L7) |
| H004 | Amazon | Scientific | — | Scientific | Disen-DBS-RQVAE + TIGER | ours | — | — | 0.0805 | — | 0.0482 | [汇总](amazon_results.md#L8) |
| H005 | Amazon | Scientific | — | Scientific | SasRec | ours | — | — | 0.09476 | — | 0.05489 | [汇总](amazon_results.md#L9) |
| H006 | Amazon | FHCKM | — | FHCKM | RQVAE + TIGER | graphstructuredcodes | — | — | 0.0146 | — | 0.0085 | [汇总](amazon_results.md#L12) |
| H007 | Amazon | FHCKM | — | FHCKM | Disen-RQVAE + TIGER | graphstructuredcodes | — | — | 0.0203 | — | 0.0126 | [汇总](amazon_results.md#L13) |
| H008 | Amazon | FHCKM | — | FHCKM | Disen-DBS-RQVAE + TIGER | graphstructuredcodes | — | — | 0.0183 | — | 0.0113 | [汇总](amazon_results.md#L14) |
| H009 | Amazon | FHCKM | — | FHCKM | SASRec | graphstructuredcodes | — | — | 0.07047 | — | 0.04932 | [汇总](amazon_results.md#L15) |
| H010 | Amazon | FHCKM | Scientific / TN¹ | Scientific / TN¹ | RQVAE + TIGER | 原表 | — | — | 0.0529 | — | 0.0288 | [汇总](amazon_results.md#L18) |
| H011 | Amazon | FHCKM | Scientific / TN¹ | Scientific / TN¹ | Disen-RQVAE + TIGER | 原表 | — | — | 0.0539 | — | 0.0290 | [汇总](amazon_results.md#L19) |
| H012 | Amazon | FHCKM | Scientific / TN¹ | Scientific / TN¹ | Disen-DBS-RQVAE + TIGER | 原表 | — | — | 0.0557 | — | 0.0305 | [汇总](amazon_results.md#L20) |
| H013 | Amazon | FHCKM | Scientific / TN¹ | Scientific / TN¹ | SASRec | 原表 | — | — | 0.030916 | — | 0.01712 | [汇总](amazon_results.md#L21) |
| H014 | NineRec | TN | — | TN | Standard RQVAE | Hao | TN · 3302 | — | 0.111276 | — | 0.064822 | [汇总](amazon_results.md#L30) · [日志](../logs/train_t5_TN.txt) |
| H015 | NineRec | TN | — | TN | Disen RQVAE | Hao | TN · 3301 | — | 0.124487 | — | 0.072578 | [汇总](amazon_results.md#L31) · [日志](../logs/train_t5_TN_dis_256.txt) |
| H016 | NineRec | TN | — | TN | SASRec | 原表 | — | — | 0.257583 | — | 0.147570 | [汇总](amazon_results.md#L32) |
| H017 | NineRec | TN | — | TN | RQVAE + TIGER | ours | — | — | 0.1431 | — | 0.0817 | [汇总](amazon_results.md#L33) |
| H018 | NineRec | TN | — | TN | Disen-RQVAE + TIGER | ours | — | — | 0.1386 | — | 0.0797 | [汇总](amazon_results.md#L34) |
| H019 | NineRec | TN | — | TN | Disen-DBS-RQVAE + TIGER | ours | — | — | 0.1404 | — | 0.0828 | [汇总](amazon_results.md#L35) |
| H020 | NineRec | Bili | — | Bili | RQVAE + TIGER | ours | — | — | 0.0029 | — | 0.0014 | [汇总](amazon_results.md#L38) |
| H021 | NineRec | Bili | — | Bili | Disen-RQVAE + TIGER | ours | — | — | 0.0027 | — | 0.0011 | [汇总](amazon_results.md#L39) |
| H022 | NineRec | Bili | — | Bili | Disen-DBS-RQVAE + TIGER | ours | — | — | 0.0030 | — | 0.0012 | [汇总](amazon_results.md#L40) |
| H023 | NineRec | Bili | — | Bili | SASRec | ours | — | — | 0.00290 | — | 0.001486 | [汇总](amazon_results.md#L41) |
| H024 | NineRec | Bili | TN | TN | RQVAE | Hao | — | — | 0.114923 | — | 0.069088 | [汇总](amazon_results.md#L44) |
| H025 | NineRec | Bili | TN | TN | Disen RQVAE | Hao | — | — | 0.113289 | — | 0.070111 | [汇总](amazon_results.md#L45) |
| H026 | NineRec | Bili_10K | TN | TN | SASRec, LR=0.003 | 原表 | — | — | 0.244273 | — | 0.140729 | [汇总](amazon_results.md#L46) |
| H027 | NineRec | Bili_10K | TN | TN | SASRec, LR=0.0015 | 原表 | — | — | 0.251299 | — | 0.148383 | [汇总](amazon_results.md#L47) |
| H028 | NineRec | Bili_10K | TN | TN | SASRec, LR=0.001 | 原表 | — | — | 0.253674 | — | 0.146313 | [汇总](amazon_results.md#L48) |
| H029 | NineRec | Bili | TN | TN | RQVAE | ours | — | — | 0.0903 | — | 0.0509 | [汇总](amazon_results.md#L49) |
| H030 | NineRec | Bili | TN | TN | Disen-RQVAE | ours | — | — | 0.0925 | — | 0.0527 | [汇总](amazon_results.md#L50) |
| H031 | NineRec | Bili | TN | TN | Disen-DBS-RQVAE | ours | — | — | 0.0923 | — | 0.0525 | [汇总](amazon_results.md#L51) |
| J001 | NineRec | Bili + QB + TN | — | all | dsdt | 三域联合 | — | 0.03817 | 0.05116 | — | — | [汇总](ninerec_results.md#L51) |
| J002 | NineRec | Bili + QB + TN | — | all | dt | 三域联合 | — | 0.029511 | 0.041725 | — | — | [汇总](ninerec_results.md#L52) |
| J003 | NineRec | Bili + QB + TN | — | all | dt_sv | 三域联合 | — | 0.027885 | 0.040576 | — | — | [汇总](ninerec_results.md#L53) |
| J004 | NineRec | Bili + QB + TN | — | all | dt_spdr | 三域联合 | — | 0.023700 | 0.033469 | — | — | [汇总](ninerec_results.md#L54) |
| J005 | NineRec | Bili + QB + TN | — | all | rqvae | 三域联合 | — | 0.022915 | 0.033173 | — | — | [汇总](ninerec_results.md#L55) |
| J006 | NineRec | Bili + QB + TN | — | all | rqkmeans | 三域联合 | — | 0.02571 | 0.037016 | — | — | [汇总](ninerec_results.md#L56) |
| J007 | NineRec | Bili + QB + TN | — | all | opq | 三域联合 | — | 0.02241 | 0.0330 | — | — | [汇总](ninerec_results.md#L57) |
| J008 | NineRec | Bili + QB + TN | — | Bili_50K | dsdt | 三域联合 | — | 0.002020 | 0.00356 | — | — | [汇总](ninerec_results.md#L58) |
| J009 | NineRec | Bili + QB + TN | — | Bili_50K | dt | 三域联合 | — | 0.002039 | 0.00356 | — | — | [汇总](ninerec_results.md#L59) |
| J010 | NineRec | Bili + QB + TN | — | Bili_50K | dt_sv | 三域联合 | — | 0.002380 | 0.004060 | — | — | [汇总](ninerec_results.md#L60) |
| J011 | NineRec | Bili + QB + TN | — | Bili_50K | dt_spdr | 三域联合 | — | 0.002160 | 0.003800 | — | — | [汇总](ninerec_results.md#L61) |
| J012 | NineRec | Bili + QB + TN | — | Bili_50K | rqvae | 三域联合 | — | 0.002379 | 0.00406 | — | — | [汇总](ninerec_results.md#L62) |
| J013 | NineRec | Bili + QB + TN | — | Bili_50K | rqkmeans | 三域联合 | — | 0.0024 | 0.00398 | — | — | [汇总](ninerec_results.md#L63) |
| J014 | NineRec | Bili + QB + TN | — | Bili_50K | opq | 三域联合 | — | 0.0022 | 0.0036 | — | — | [汇总](ninerec_results.md#L64) |
| J015 | NineRec | Bili + QB + TN | — | QB | dsdt | 三域联合 | — | 0.1331 | 0.16956 | — | — | [汇总](ninerec_results.md#L65) |
| J016 | NineRec | Bili + QB + TN | — | QB | dt | 三域联合 | — | 0.102866 | 0.141237 | — | — | [汇总](ninerec_results.md#L66) |
| J017 | NineRec | Bili + QB + TN | — | QB | dt_sv | 三域联合 | — | 0.093556 | 0.133563 | — | — | [汇总](ninerec_results.md#L67) |
| J018 | NineRec | Bili + QB + TN | — | QB | dt_spdr | 三域联合 | — | 0.079731 | 0.110879 | — | — | [汇总](ninerec_results.md#L68) |
| J019 | NineRec | Bili + QB + TN | — | QB | rqvae | 三域联合 | — | 0.07493 | 0.1060 | — | — | [汇总](ninerec_results.md#L69) |
| J020 | NineRec | Bili + QB + TN | — | QB | rqkmeans | 三域联合 | — | 0.08774 | 0.1232 | — | — | [汇总](ninerec_results.md#L70) |
| J021 | NineRec | Bili + QB + TN | — | QB | opq | 三域联合 | — | 0.0923 | 0.1109 | — | — | [汇总](ninerec_results.md#L71) |
| J022 | NineRec | Bili + QB + TN | — | TN | dsdt | 三域联合 | — | 0.04438 | 0.06511 | — | — | [汇总](ninerec_results.md#L72) |
| J023 | NineRec | Bili + QB + TN | — | TN | dt | 三域联合 | — | 0.033150 | 0.048884 | — | — | [汇总](ninerec_results.md#L73) |
| J024 | NineRec | Bili + QB + TN | — | TN | dt_sv | 三域联合 | — | 0.033398 | 0.049379 | — | — | [汇总](ninerec_results.md#L74) |
| J025 | NineRec | Bili + QB + TN | — | TN | dt_spdr | 三域联合 | — | 0.027856 | 0.038989 | — | — | [汇总](ninerec_results.md#L75) |
| J026 | NineRec | Bili + QB + TN | — | TN | rqvae | 三域联合 | — | 0.02810 | 0.0413 | — | — | [汇总](ninerec_results.md#L76) |
| J027 | NineRec | Bili + QB + TN | — | TN | rqkmeans | 三域联合 | — | 0.02899 | 0.04314 | — | — | [汇总](ninerec_results.md#L77) |
| J028 | NineRec | Bili + QB + TN | — | TN | opq | 三域联合 | — | 0.02543 | 0.04105 | — | — | [汇总](ninerec_results.md#L78) |
| L001 | Amazon | Beauty | — | Beauty | Semantic T5 | 原生 T5 | 10447 SIDs | — | 0.025533 | — | 0.014704 | [日志](../logs/80%20epoches) |
| L002 | NineRec | TN | — | TN | Semantic T5 | 原生 T5 | 67736 SIDs | — | 0.126169 | — | 0.073649 | [日志](../logs/TN%20training%20) |
| L003 | NineRec | TN | — | TN | Disen + Semantic T5 (K=64) | 原生 T5 | 43989 SIDs | — | 0.068824 | — | 0.041900 | [日志](../logs/TN%20training%2064%20codebook) |
| L004 | NineRec | Bili | TN | TN | Semantic T5 | 原生 T5 | 67736 SIDs | — | 0.107813 | — | 0.063267 | [日志](../logs/finetune) |
| L005 | NineRec | TN | — | TN | GRID DisRQVAE · nodup | GRID | — | 0.11835139244794846 | 0.16134777665138245 | 0.08492475003004074 | 0.09878957271575928 | [日志](../logs/GRID_disRQVAE_nodup) |
| L006 | 未注明 | 未注明 | — | 未注明 | GRID DisRQVAE · dedup | GRID | — | 0.11157290637493134 | 0.15729057788848877 | 0.08047997206449509 | 0.09521030634641647 | [日志](../logs/GRID_disRQVAE_dedup) |
| tn-paired-decode-008 · 42 · TN · A | NineRec | TN | — | TN | Semantic T5 | 全域 trie / 全域物品 | 8752 SID | 0.08030280540299836 | 0.11627331651081095 | 0.056977933338697655 | 0.06864164714710908 | [PR #7](https://github.com/haowu1937/disid_git/pull/7) |
| tn-paired-decode-008 · 42 · TN · B | NineRec | TN | — | TN | Semantic T5 | 全域 trie / TN 物品 | 8752 SID | 0.08124288753649003 | 0.11795556874969076 | 0.05759866613530031 | 0.06949724884865521 | [PR #7](https://github.com/haowu1937/disid_git/pull/7) |
| tn-paired-decode-008 · 42 · TN · C | NineRec | TN | — | TN | Semantic T5 | TN trie / TN 物品 | 3197 SID | 0.08124288753649003 | 0.11800504675671664 | 0.05759866613530031 | 0.06951155120016271 | [PR #7](https://github.com/haowu1937/disid_git/pull/7) |

¹ Amazon 迁移组的小节标题写 FHCKM → Scientific，逐行的微调与测试列写 TN。待运行产物核实后再修正。NineRec 早期迁移小节标题为 Bili10K → TN，逐行保留 Bili 或 Bili_10K。联合训练中 all 的聚合权重未知，Bili_50K 采用原文件完整表的名称，前表重复项只计一次。GRID dedup 日志只给测试指标，数据集未标明。

联合训练变体可参照这些 tokenizer 配置（历史主表未记录每行的确切 YAML 或运行 SHA）：[rqvae](../configs/train_sid_ninerec_qwen.yaml)、[dt](../configs/train_sid_dtrqvae_ninerec_qwen.yaml)、[dsdt](../configs/train_sid_ninerec_qwen_ds_dt.yaml)、[dt_sv](../configs/train_sid_ninerec_qwen_dt_shared.yaml)、[dt_spdr](../configs/train_sid_ninerec_qwen_dt_spdr.yaml)、[rqkmeans](../configs/train_sid_ninerec_qwen_rqkmeans.yaml)、[opq](../configs/train_sid_ninerec_qwen_opq.yaml)。

## 推荐运行详情

编号与主表相同。配置链接给出仓中保存的版本。历史运行可能复用过同名 YAML；候选 SID 数、选模轮次和指标优先采用日志。其余历史汇总没有逐行绑定运行配置、seed 或候选清单。

| 记录 | 配置 / 运行设置 | 唯一候选 SID | 测试样本 | 最佳 epoch | 最佳验证 nDCG@10 | 测试 loss | 出处 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| H014 | [train_t5_TN](../configs/train_t5_TN.yaml) | 3302 | 20211 | 96 | 0.147966 | 3.695746 | [测试日志](../logs/train_t5_TN.txt) |
| H015 | [train_t5_TN_dis_256](../configs/train_t5_TN_dis_256.yaml) | 3301 | 20211 | 123 | 0.155097 | 3.825483 | [测试日志](../logs/train_t5_TN_dis_256.txt) |
| L001 | [train_t5_beauty](../configs/train_t5_beauty.yaml) | 10447 | 22363 | 79 | 0.025032 | 3.163613 | [测试日志](../logs/80%20epoches) |
| L002 | [train_t5_TN](../configs/train_t5_TN.yaml) | 67736 | 20211 | 162 | 0.151190 | 4.090841 | [测试日志](../logs/TN%20training%20) |
| L003 | [train_t5_TN_dis_64](../configs/train_t5_TN_dis_64.yaml) | 43989 | 20211 | 126 | 0.087753 | 3.095479 | [测试日志](../logs/TN%20training%2064%20codebook) |
| L004 | [finetune_t5_TN](../configs/finetune_t5_TN.yaml) | 67736 | 20211 | 165 | 0.148829 | 3.761328 | [测试日志](../logs/finetune) |
| L005 | tiger_train_flat · 3 层 | — | — | — | — | 12.513312339782715 | [测试日志](../logs/GRID_disRQVAE_nodup) |
| L006 | dedup（日志名） | — | — | — | — | 11.899174690246582 | [测试日志](../logs/GRID_disRQVAE_dedup) |

### NineRec 解码候选核验

`ninerec-catalog-004` 在 `aistar-server2` 上调用原生 T5 的 `build_sid_mappings`。它逐行读取配置文件指向的 SID 映射，每个不同的完整 SID 在解码前缀树中占一个候选。以下三份仓库文件的 SHA-256 与服务器副本一致。联合文件内嵌的域顺序为 QB、TN，两份单域文件的物品到 SID 映射分别与联合文件中的对应域完全一致。[验收记录](https://github.com/haowu1937/disid_git/pull/3)

| 仓库映射文件 | 域 | 域内物品记录数 | 唯一完整 SID 数 |
| --- | --- | ---: | ---: |
| `semantic_ids_domain_0.pt` | QB | 6,121 | 5,687 |
| `semantic_ids_domain_1.pt` | TN | 3,334 | 3,197 |
| `semantic_ids_all.pt` | QB + TN | 9,455 | 8,752 |

两个域共享 132 个完整 SID。另有 330 个原始 item ID 在两个域中重号，每个重号在两域的 SID 均不同；此双域文件若用于仅按原始 item ID 建索引的序列加载器，后读入的记录会覆盖前一条。[序列加载代码](../src/data_loading/semantic_dataset.py#L275)

历史记录 H014（TN 直接训练）为 3,302 个候选，L002（TN 直接训练）与 L004（Bili → TN 微调）均为 67,736 个候选，三者各评测 20,211 条样本。当前三份仓库映射均无法重现这两个候选数，历史配置指定路径在 2 号机上也未找到对应文件。独立碰撞日志记录另一份全域文件有 69,628 条物品记录和 67,736 个唯一 SID。L002 与 L004 的候选数相同，但运行日志缺少候选内容指纹，两个集合是否完全一致尚待核实。[历史碰撞日志](../logs/ninerec_collision_analysis)

### tn-paired-decode-008 · TN 配对解码

A、B、C 三组共用 seed 42、第 126 轮 checkpoint 和完整 TN 测试集。训练共 141 轮、61,943 个滑窗，在 2,048 个验证样本上按 TN nDCG@10 选模（最佳 0.15087419295852025）。测试用户 20,211，beam 10。全域为 QB + TN（9,455 条物品记录、8,752 个唯一 SID），TN 为 3,334 条物品记录、3,197 个唯一 SID。每个 SID 按固定哈希优先级选一个物品。[训练配置](https://github.com/haowu1937/disid_git/blob/bec006c4d7447d82acf9641e43797e97887ee2e2/configs/train_t5_TN.yaml) · [配对评测代码](https://github.com/haowu1937/disid_git/blob/bec006c4d7447d82acf9641e43797e97887ee2e2/lab/paired_decode.py) · [样本、目录及 checkpoint SHA-256](https://github.com/haowu1937/disid_git/blob/d1bf70e9e230fac8297b66cbd0fdee05e32a4c94/results/tn-paired-decode-008/paired.json)

同一批测试用户上计算绝对指标差，括号内为按用户配对 bootstrap 2,000 次得到的 95% 区间。

| 指标 | C − A | C − B |
| --- | --- | --- |
| recall@5 | 0.000940082 [0.000544258, 0.001385384] | 0.000000000 [0.000000000, 0.000000000] |
| recall@10 | 0.001731730 [0.001187472, 0.002325466] | 0.000049478 [0.000000000, 0.000148434] |
| ndcg@5 | 0.000620733 [0.000345955, 0.000933032] | 0.000000000 [0.000000000, 0.000000000] |
| ndcg@10 | 0.000869904 [0.000560738, 0.001203822] | 0.000014302 [0.000000000, 0.000042907] |

## Tokenizer 训练结果

每份训练日志取最后一个有数值的 epoch，同时列出最低物品碰撞率及其 epoch。完成状态以日志中的 final checkpoint 为准。“截断”表示日志止于该轮。碰撞率按 0–1 表示，item 指落入碰撞桶的物品占比，group 指发生碰撞的不同 SID 占比。日志链接保留逐层及逐 epoch 明细。YAML 按运行命令、实验名或输出路径关联，表示仓内对应配置版本；以日志确认当次生效的值。

| 数据 | 运行 / 原日志 | 末轮 | 状态 | Loss | Recon | Codebook | Commit | PPL | Collision item | Collision group | 最低 item @ epoch |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Beauty | [amazon run](../logs/amazon%20run) · [YAML](../configs/amazon_train_sid.yaml) | 200 | 完成 | 0.000237 | 0.000217 | 0.000016 | — | 279.4 | 0.0739 | 0.0368 | 0.0720 @ 195 |
| NineRec · Bili/QB/TN | [kmeans 20 batches + 0.0001 lr](../logs/kmeans%2020%20batches%20%2B%200.0001%20lr) · [YAML](../configs/train_sid_ninerec_init_kmeans.yaml) | 200 | 完成 | 0.003982 | 0.000358 | 0.002899 | — | 485.6 | 0.3257 | 0.1448 | 0.3257 @ 200 |
| NineRec · Bili/QB/TN | [random 0.001 lr](../logs/random%200.001%20lr) · [YAML](../configs/train_sid_ninerec_init_kmeans.yaml) | 200 | 完成 | 0.000877 | 0.000356 | 0.000417 | — | 722.7 | 0.0512 | 0.0247 | 0.0445 @ 61 |
| FHCKM | [FHCKM](../logs/train_FHCKM.txt) · [YAML](../configs/train_sid_FHCKM.yaml) | 200 | 完成 | 0.048284 | 0.018920 | 0.023491 | — | 644.5 | 0.2934 | 0.0942 | 0.2893 @ 47 |
| FHCKM | [FHCKM_DISEN](../logs/train_FHCKM_DISEN.txt) · [YAML](../configs/train_sid_FHCKM_disen.yaml) | 40 | 截断 | 0.055366 | 0.020045 | 0.028256 | — | 507.1 | 0.3504 | 0.1538 | 0.3478 @ 39 |
| FHCKM + Scientific | [FHKCKM_S](../logs/train_FHKCKM_S.txt) · [YAML](../configs/train_sid_FHCKM%2BS.yaml) | 200 | 完成 | 0.068403 | 0.018406 | 0.039998 | — | 617.1 | 0.3315 | 0.0996 | 0.3295 @ 191 |
| FHCKM + Scientific | [FHKCKM_S_disen_exp0](../logs/train_FHKCKM_S_disen_exp0.txt) · [YAML](../configs/train_sid_FHCKM%2BS_disen_exp0.yaml) | 200 | 完成 | 0.047879 | 0.019124 | 0.023004 | 0.023004 | 650.9 | 0.2806 | 0.0909 | 0.2796 @ 177 |
| FHCKM + Scientific | [FHKCKM_S_disen_exp0_seed_45](../logs/train_FHKCKM_S_disen_exp0_seed_45.txt) · [YAML](../configs/train_sid_FHCKM%2BS_disen_exp0_seed45.yaml) | 200 | 完成 | 0.027616 | 0.022592 | 0.004019 | 0.004019 | 632.0 | 0.2293 | 0.0963 | 0.2284 @ 166 |
| FHCKM + Scientific | [FHKCKM_S_disen_exp1](../logs/train_FHKCKM_S_disen_exp1.txt) · [YAML](../configs/train_sid_FHCKM%2BS_disen_exp1.yaml) | 200 | 完成 | 0.028109 | 0.026103 | 0.001605 | 0.001605 | 378.7 | 0.6379 | 0.3463 | 0.6155 @ 167 |
| FHCKM + Scientific | [FHKCKM_S_disen_exp2](../logs/train_FHKCKM_S_disen_exp2.txt) · [YAML](../configs/train_sid_FHCKM%2BS_disen_exp2.yaml) | 200 | 完成 | 0.028180 | 0.025953 | 0.001781 | 0.001781 | 379.3 | 0.6840 | 0.3870 | 0.6151 @ 146 |
| FHCKM + Scientific | [FHKCKM_S_disen_exp3](../logs/train_FHKCKM_S_disen_exp3.txt) · [YAML](../configs/train_sid_FHCKM%2BS_disen_exp3.yaml) | 200 | 完成 | 0.028211 | 0.026077 | 0.001708 | 0.001708 | 389.9 | 0.6479 | 0.3589 | 0.5916 @ 166 |
| Newsfeed | [newsfeed_sid_512dim](../logs/train_newsfeed_sid_512dim.txt) · [YAML](../configs/train_sid_newsfeed_3.yaml) | 200 | 完成 | 0.017147 | 0.003520 | 0.009734 | — | 1128.2 | 0.5966 | 0.2738 | 0.5956 @ 196 |
| Newsfeed | [newsfeed_sid_commit_kmeans_nonorm_sameencoder](../logs/train_newsfeed_sid_commit_kmeans_nonorm_sameencoder.txt) · [YAML](../configs/train_sid_newsfeed_commiment_kmeans_nonorm.yaml) | 200 | 完成 | 0.010210 | 0.003673 | 0.003269 | — | 1347.4 | 0.4880 | 0.2060 | 0.4707 @ 1 |
| Newsfeed | [newsfeed_sid_kmeans_128d](../logs/train_newsfeed_sid_kmeans_128d.txt) · [YAML](../configs/train_sid_newsfeed_5.yaml) | 200 | 完成 | 0.025841 | 0.003452 | 0.015992 | — | 1399.6 | 0.5477 | 0.2397 | 0.5357 @ 18 |
| Newsfeed | [newsfeed_sid_large_batch](../logs/train_newsfeed_sid_large_batch.txt) · [YAML](../configs/train_sid_newsfeed_1.yaml) | 200 | 完成 | 0.027839 | 0.003570 | 0.019415 | — | 1411.7 | 0.5114 | 0.2251 | 0.5114 @ 200 |
| Newsfeed | [newsfeed_sid_large_commiment](../logs/train_newsfeed_sid_large_commiment.txt) · [YAML](../configs/train_sid_newsfeed_commiment.yaml) | 200 | 完成 | 0.009741 | 0.003756 | 0.002993 | — | 1184.3 | 0.4987 | 0.2014 | 0.4870 @ 78 |
| Newsfeed | [newsfeed_sid_large_commiment_kmeans](../logs/train_newsfeed_sid_large_commiment_kmeans.txt) · [YAML](../configs/train_sid_newsfeed_commiment_kmeans.yaml) | 13 | 截断 | 0.014913 | 0.003666 | 0.003749 | — | 1371.0 | 0.5040 | 0.2156 | 0.4927 @ 3 |
| Newsfeed | [newsfeed_sid_largedim](../logs/train_newsfeed_sid_largedim.txt) · [YAML](../configs/train_sid_newsfeed_2.yaml) | 200 | 完成 | 0.021871 | 0.003407 | 0.013188 | — | 1355.0 | 0.5263 | 0.2301 | 0.5150 @ 74 |
| FHCKM + Scientific | [sid_FHCKM_S_domain_sampling_dt_exp1](../logs/train_sid_FHCKM_S_domain_sampling_dt_exp1.txt) · [YAML](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp1.yaml) | 200 | 完成 | 0.039516 | 0.019102 | 0.016332 | 0.016332 | 487.1 | 0.3515 | 0.1301 | 0.3489 @ 195 |
| FHCKM + Scientific | [sid_FHCKM_S_domain_sampling_dt_exp2](../logs/train_sid_FHCKM_S_domain_sampling_dt_exp2.txt) · [YAML](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp2.yaml) | 200 | 完成 | 0.031800 | 0.025539 | 0.005009 | 0.005009 | 219.1 | 0.9280 | 0.6583 | 0.9038 @ 77 |
| FHCKM + Scientific | [sid_FHCKM_S_domain_sampling_dt_exp3](../logs/train_sid_FHCKM_S_domain_sampling_dt_exp3.txt) · [YAML](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp3.yaml) | 200 | 完成 | 0.031716 | 0.025522 | 0.004955 | 0.004955 | 199.8 | 0.9150 | 0.6360 | 0.8762 @ 84 |
| FHCKM + Scientific | [sid_FHCKM_S_domain_sampling_dt_exp4](../logs/train_sid_FHCKM_S_domain_sampling_dt_exp4.txt) · [YAML](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp4.yaml) | 200 | 完成 | 0.028267 | 0.023174 | 0.004075 | 0.004075 | 400.9 | 0.4458 | 0.2124 | 0.4338 @ 175 |
| FHCKM + Scientific | [sid_FHCKM_S_domain_sampling_dt_exp5](../logs/train_sid_FHCKM_S_domain_sampling_dt_exp5.txt) · [YAML](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp5.yaml) | 200 | 完成 | 0.033967 | 0.020993 | 0.010379 | 0.010379 | 631.3 | 0.2564 | 0.0957 | 0.2550 @ 198 |

缺少可用 epoch 分数的日志：[log1](../logs/log1)、[train_FHKCKM_S_disen.txt](../logs/train_FHKCKM_S_disen.txt)、[train_FHKCKM_S_disen_exp4.txt](../logs/train_FHKCKM_S_disen_exp4.txt)、[train_newsfeed_sid.txt](../logs/train_newsfeed_sid.txt)、[train_newsfeed_sid_kmeans_256d.txt](../logs/train_newsfeed_sid_kmeans_256d.txt)。

NineRec 的独立碰撞审计记录 69,628 个物品、67,736 个唯一 SID、3,563 个碰撞物品，item/group 碰撞率为 0.0512/0.0247，三层覆盖率为 1.0000/0.9922/0.9180。[审计日志](../logs/ninerec_collision_analysis)

输入 embedding 近邻诊断按 JSON 内容归属 Amazon Beauty（12,101 个物品，768 维）。各相似度阈值的碰撞比例为 0.99 → 0.012147756383769937，0.97 → 0.14874803735228492，0.95 → 0.404512023799686，0.9 → 0.9341376745723494。[原始 JSON](../scripts/input_collision_check_output_ninerec/collision_summary.json)

## 配置索引

下列为初始化提交所依据的全部 YAML。训练表展示声明值；文件中的完整配置含优化器、初始化、采样与损失参数。配置存在仅说明可追溯到该设置。只有上文列出的汇总或日志提供实际分数。

| Tokenizer 配置 | 输入域 | 方法 / 变体 | 输入维 | 隐维 | 层/子码本×K | 共享层 | 平衡采样 (ρ, τ) | Seed | Batch | LR | Epoch/迭代 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [amazon](../configs/amazon.yaml) | QB + TN | baseline | 768 | 256 | 3×256 | — | — | 42 | 256 | 0.001 | 200 |
| [amazon_train_sid](../configs/amazon_train_sid.yaml) | beauty | baseline | 768 | 128 | 3×256 | — | — | 42 | 1024 | 5e-05 | 200 |
| [baseline](../configs/baseline.yaml) | QB + TN | baseline | 768 | 256 | 3×256 | — | — | 42 | 256 | 0.001 | 200 |
| [train_sid_FHCKM+S](../configs/train_sid_FHCKM%2BS.yaml) | FHCKM + Scientific | baseline | 768 | 128 | 3×256 | — | — | 42 | 4096 | 0.0015 | 200 |
| [train_sid_FHCKM+S_disen](../configs/train_sid_FHCKM%2BS_disen.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.001 | 200 |
| [train_sid_FHCKM+S_disen_exp0](../configs/train_sid_FHCKM%2BS_disen_exp0.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.0012 | 200 |
| [train_sid_FHCKM+S_disen_exp0_seed45](../configs/train_sid_FHCKM%2BS_disen_exp0_seed45.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 45 | 4096 | 0.0012 | 200 |
| [train_sid_FHCKM+S_disen_exp1](../configs/train_sid_FHCKM%2BS_disen_exp1.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.0013 | 200 |
| [train_sid_FHCKM+S_disen_exp2](../configs/train_sid_FHCKM%2BS_disen_exp2.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.0014 | 200 |
| [train_sid_FHCKM+S_disen_exp3](../configs/train_sid_FHCKM%2BS_disen_exp3.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.0016 | 200 |
| [train_sid_FHCKM+S_disen_exp4](../configs/train_sid_FHCKM%2BS_disen_exp4.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.0012 | 200 |
| [train_sid_FHCKM](../configs/train_sid_FHCKM.yaml) | Food + Home + CDs + Kindle + Movies | baseline | 768 | 128 | 3×256 | — | — | 42 | 4096 | 0.001 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt](../configs/train_sid_FHCKM_S_domain_sampling_dt.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 4096 | 0.0011 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp1](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp1.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 100 | 4096 | 0.0013 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp2](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp2.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 100 | 4096 | 0.0014 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp3](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp3.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 4096 | 0.0011 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp4](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp4.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.4) | 45 | 4096 | 0.0012 | 200 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp5](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp5.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.15, 0.2) | 45 | 4096 | 0.0012 | 400 |
| [train_sid_FHCKM_S_domain_sampling_dt_exp6](../configs/train_sid_FHCKM_S_domain_sampling_dt_exp6.yaml) | FHCKM + Scientific | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.15, 0.2) | 45 | 4096 | 0.0012 | 400 |
| [train_sid_FHCKM_disen](../configs/train_sid_FHCKM_disen.yaml) | Food + Home + CDs + Kindle + Movies | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 4096 | 0.001 | 200 |
| [train_sid_dtrqvae_ninerec_qwen](../configs/train_sid_dtrqvae_ninerec_qwen.yaml) | QB + TN + Bili | disentangle | 2048 | 128 | 3×256 | 1 | — | 42 | 256 | 0.001 | 200 |
| [train_sid_newsfeed](../configs/train_sid_newsfeed.yaml) | Newsfeed | baseline | 128 | 64 | 3×512 | — | — | 42 | 4096 | 0.0005 | 200 |
| [train_sid_newsfeed_1](../configs/train_sid_newsfeed_1.yaml) | Newsfeed | baseline | 128 | 64 | 3×512 | — | — | 42 | 40960 | 0.0005 | 200 |
| [train_sid_newsfeed_2](../configs/train_sid_newsfeed_2.yaml) | Newsfeed | baseline | 128 | 128 | 3×512 | — | — | 42 | 40960 | 0.0005 | 200 |
| [train_sid_newsfeed_3](../configs/train_sid_newsfeed_3.yaml) | Newsfeed | baseline | 128 | 512 | 3×512 | — | — | 42 | 81920 | 0.0005 | 200 |
| [train_sid_newsfeed_4](../configs/train_sid_newsfeed_4.yaml) | Newsfeed | baseline | 128 | 256 | 3×512 | — | — | 42 | 40960 | 0.0007 | 200 |
| [train_sid_newsfeed_5](../configs/train_sid_newsfeed_5.yaml) | Newsfeed | baseline | 128 | 128 | 3×512 | — | — | 42 | 40960 | 0.0008 | 200 |
| [train_sid_newsfeed_commiment](../configs/train_sid_newsfeed_commiment.yaml) | Newsfeed | baseline | 128 | 64 | 3×512 | — | — | 42 | 4096 | 0.0008 | 200 |
| [train_sid_newsfeed_commiment_kmeans](../configs/train_sid_newsfeed_commiment_kmeans.yaml) | Newsfeed | baseline | 128 | 64 | 3×512 | — | — | 42 | 4096 | 0.001 | 200 |
| [train_sid_newsfeed_commiment_kmeans_nonorm](../configs/train_sid_newsfeed_commiment_kmeans_nonorm.yaml) | Newsfeed | baseline | 128 | 64 | 3×512 | — | — | 42 | 4096 | 0.0005 | 200 |
| [train_sid_ninerec](../configs/train_sid_ninerec.yaml) | QB + TN + Bili | baseline | 768 | 128 | 3×256 | — | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_dis](../configs/train_sid_ninerec_dis.yaml) | QB + TN + Bili | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_dis_128](../configs/train_sid_ninerec_dis_128.yaml) | QB + TN + Bili | disentangle | 768 | 128 | 3×128 | 1 | — | 42 | 256 | 0.0002 | 200 |
| [train_sid_ninerec_dis_256](../configs/train_sid_ninerec_dis_256.yaml) | QB + TN + Bili | disentangle | 768 | 128 | 3×256 | 1 | — | 42 | 256 | 0.0005 | 200 |
| [train_sid_ninerec_domain_sampling_dt](../configs/train_sid_ninerec_domain_sampling_dt.yaml) | QB + TN + Bili | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 256 | 0.0004 | 200 |
| [train_sid_ninerec_init_kmeans](../configs/train_sid_ninerec_init_kmeans.yaml) | QB + TN + Bili | baseline | 768 | 64 | 3×256 | — | — | 42 | 1024 | 0.001 | 200 |
| [train_sid_ninerec_qwen](../configs/train_sid_ninerec_qwen.yaml) | QB + TN + Bili | baseline | 2048 | 128 | 3×256 | — | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_domain_sampling_dt](../configs/train_sid_ninerec_qwen_domain_sampling_dt.yaml) | QB + TN + Bili | disentangle | 768 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 256 | 0.0004 | 200 |
| [train_sid_ninerec_qwen_ds_dt](../configs/train_sid_ninerec_qwen_ds_dt.yaml) | QB + TN + Bili | disentangle | 2048 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_dt_shared](../configs/train_sid_ninerec_qwen_dt_shared.yaml) | QB + TN + Bili | shared_vocab | 2048 | 128 | 3×256 | 1 | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_dt_spdr](../configs/train_sid_ninerec_qwen_dt_spdr.yaml) | QB + TN + Bili | spdr | 2048 | 128 | 3×256 | 1 | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_dt_spdr_ds](../configs/train_sid_ninerec_qwen_dt_spdr_ds.yaml) | QB + TN + Bili | spdr_ds | 2048 | 128 | 3×256 | 1 | — | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_dt_sprd](../configs/train_sid_ninerec_qwen_dt_sprd.yaml) | QB + TN + Bili | disentangle | 2048 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 256 | 0.001 | 200 |
| [train_sid_ninerec_qwen_opq](../configs/train_sid_ninerec_qwen_opq.yaml) | QB + TN + Bili | opq | 2048 | — | 32×256 | — | — | 42 | 256 | — | — |
| [train_sid_ninerec_qwen_rqkmeans](../configs/train_sid_ninerec_qwen_rqkmeans.yaml) | QB + TN + Bili | rqkmeans | 2048 | — | 3×256 | — | — | 42 | 256 | — | 20 |
| [train_sid_ninerec_qwen_shared](../configs/train_sid_ninerec_qwen_shared.yaml) | QB + TN + Bili | disentangle | 2048 | 128 | 3×256 | 1 | temperature (0.4, 0.5) | 42 | 256 | 0.001 | 200 |

| 其余配置 | 阶段 | checkpoint / SID 文件名 | Beam |
| --- | --- | --- | --- |
| [evaluate_t5_beauty](../configs/evaluate_t5_beauty.yaml) | 推荐评测 | semantic_ids_all.pt | 20 |
| [finetune_t5_TN](../configs/finetune_t5_TN.yaml) | 推荐训练 / 微调 | semantic_ids_all.pt | 10 |
| [generate](../configs/generate.yaml) | SID 导出 | final.pt | — |
| [generate_FHCKM_S](../configs/generate_FHCKM_S.yaml) | SID 导出 | final.pt | — |
| [generate_FHCKM_S_disen](../configs/generate_FHCKM_S_disen.yaml) | SID 导出 | final.pt | — |
| [generate_FHCKM_S_domain_balance_dt](../configs/generate_FHCKM_S_domain_balance_dt.yaml) | SID 导出 | epoch_230.pt | — |
| [generate_FHCKM_S_domain_balance_dt_exp6](../configs/generate_FHCKM_S_domain_balance_dt_exp6.yaml) | SID 导出 | final.pt | — |
| [generate_beauty](../configs/generate_beauty.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec](../configs/generate_ninerec.yaml) | SID 导出 | epoch_060.pt | — |
| [generate_ninerec_128](../configs/generate_ninerec_128.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec_256](../configs/generate_ninerec_256.yaml) | SID 导出 | epoch_060.pt | — |
| [generate_ninerec_256_incremental_id](../configs/generate_ninerec_256_incremental_id.yaml) | SID 导出 | epoch_060.pt | — |
| [generate_ninerec_64](../configs/generate_ninerec_64.yaml) | SID 导出 | epoch_170.pt | — |
| [generate_ninerec_domain_balance_dt](../configs/generate_ninerec_domain_balance_dt.yaml) | SID 导出 | epoch_080.pt | — |
| [generate_ninerec_dsdtrqvae_qwen](../configs/generate_ninerec_dsdtrqvae_qwen.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec_dtrqvae_qwen](../configs/generate_ninerec_dtrqvae_qwen.yaml) | SID 导出 | epoch_180.pt | — |
| [generate_ninerec_qwen](../configs/generate_ninerec_qwen.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec_spdr_ds_qwen](../configs/generate_ninerec_spdr_ds_qwen.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec_spdr_qwen](../configs/generate_ninerec_spdr_qwen.yaml) | SID 导出 | final.pt | — |
| [generate_ninerec_sv_qwen](../configs/generate_ninerec_sv_qwen.yaml) | SID 导出 | final.pt | — |
| [generate_sid_ninerec_qwen_rqkmeans](../configs/generate_sid_ninerec_qwen_rqkmeans.yaml) | SID 导出 | rqkmeans_final.pt | — |
| [hierarchical](../configs/hierarchical.yaml) | 空配置 | — | — |
| [pretrain_t5_Bili](../configs/pretrain_t5_Bili.yaml) | 推荐训练 / 微调 | semantic_ids_all.pt | 10 |
| [test_t5_TN](../configs/test_t5_TN.yaml) | 推荐评测 | semantic_ids_all.pt | 20 |
| [train_t5_FHCKM_pretrain](../configs/train_t5_FHCKM_pretrain.yaml) | 推荐训练 / 微调 | semantic_ids_domain_1.pt | 10 |
| [train_t5_TN](../configs/train_t5_TN.yaml) | 推荐训练 / 微调 | semantic_ids_domain_1.pt | 10 |
| [train_t5_TN_dis_128](../configs/train_t5_TN_dis_128.yaml) | 推荐训练 / 微调 | semantic_ids_all.pt | 10 |
| [train_t5_TN_dis_256](../configs/train_t5_TN_dis_256.yaml) | 推荐训练 / 微调 | semantic_ids_domain_1.pt | 10 |
| [train_t5_TN_dis_64](../configs/train_t5_TN_dis_64.yaml) | 推荐训练 / 微调 | semantic_ids_all.pt | 10 |
| [train_t5_beauty](../configs/train_t5_beauty.yaml) | 推荐训练 / 微调 | semantic_ids_all.pt | 10 |

## 追加结果

后续实验验收时，在同一次结果登记中追加主表行和对应的运行详情。每个 job、seed、候选协议及评测域各占一条主表记录；不同域共用同一结果 PR 时复用链接。重跑另增记录并引用旧记录，避免覆盖已报告的结果。

新行用 job ID、seed 和评测域组成唯一记录号，并在来源列链接已验收的结果 PR 或归档。运行详情附实际代码 SHA、完整配置、数据版本、候选物品清单标识、物品数与唯一 SID 数、选模指标、beam、碰撞处理和测试样本数。多 seed 均值另起汇总行，注明 seed 数和波动；跨域总体标明宏平均或样本加权。缺失指标填“—”，独立复评和原始汇总分别保留。
