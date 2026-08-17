# Sapiens2 1B アンカー

Sapiens2 アンカーは PEFT 学習に人物構造の補助損失を追加します。Identity は `facebook/sapiens2-pretrain-1b`、Dense は公式 1B の pose・seg・normal・pointmap・matting を使用します。

Dense は完了した optimizer step 8 回ごとに固定順で 1 タスクだけ実行します。Identity と衝突した場合は Identity を先に実行し、Dense は失わず次の step に延期されます。キュー状態は checkpoint に保存されます。

学習前 preflight は保存済み resize/crop を正確に再現し、画像を 1 枚ずつ遅延ロードし、teacher を 1 個だけ常駐させます。target は checksum 付き Safetensors として atomic に保存され、非公開 path は hash のみです。既定は model が `~/.cache/huggingface/hub`、target が `~/.cache/simpletuner/sapiens2_dense` です。

Dense anchoring を有効にすると、versioned VAE-cache namespace `.dense-anchor-v1.pt` が自動的に使われます。既存 latent は変更されず、整合した latent は一度生成された後に再利用されます。

16 GB GPU では TAE と `keep_loaded=false` を推奨します。中断後は完全な target を再利用し、不足・破損分だけ再構築します。asset、metric、復旧手順の詳細は[英語版](SAPIENS2_ANCHORS.md)を参照してください。
