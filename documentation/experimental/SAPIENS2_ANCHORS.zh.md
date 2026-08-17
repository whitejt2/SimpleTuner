# Sapiens2 1B 锚定

Sapiens2 锚定为 PEFT 训练加入可选的人体结构监督。身份锚定使用 `facebook/sapiens2-pretrain-1b`；稠密锚定轮换官方 1B 的 pose、seg、normal、pointmap 和 matting 模型。

每完成八个优化器步骤运行一个稠密任务，顺序固定。与身份任务冲突时先运行身份任务，稠密任务延后一步且不会丢失。队列状态保存在 checkpoint 中。

训练前 preflight 会精确重放已保存的 resize/crop，每次仅延迟加载一张图且只驻留一个 teacher。target 以带 checksum 的原子 Safetensors 保存，私有路径仅以哈希表示。默认模型缓存为 `~/.cache/huggingface/hub`，target 缓存为 `~/.cache/simpletuner/sapiens2_dense`。

启用 dense anchoring 后会自动使用版本化的 VAE 缓存命名空间 `.dense-anchor-v1.pt`。现有 latent 不会被修改；对齐后的 latent 只生成一次并在后续运行中复用。

16 GB GPU 建议使用 TAE 并保持 `keep_loaded=false`。中断重启后会复用完整 target，仅重建缺失或损坏项。asset、指标和恢复细节见[主指南](SAPIENS2_ANCHORS.md)。
