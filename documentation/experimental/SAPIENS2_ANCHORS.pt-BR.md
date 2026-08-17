# Âncoras Sapiens2 1B

As âncoras Sapiens2 acrescentam supervisão humana opcional ao treinamento PEFT. A identidade usa `facebook/sapiens2-pretrain-1b`; as âncoras densas alternam pose, segmentação, normal, pointmap e matting com os cinco modelos oficiais 1B.

Uma tarefa densa roda a cada oito passos concluídos do otimizador, em ordem fixa. Se houver colisão com identidade, identidade roda primeiro e a tarefa densa é adiada sem ser perdida. O estado da fila faz parte do checkpoint.

Antes do treino, o preflight reproduz exatamente resize/crop, carrega uma imagem por vez, mantém apenas um teacher residente e grava Safetensors atômicos com checksum. Caminhos privados aparecem apenas como hashes. O padrão é `~/.cache/huggingface/hub` para modelos e `~/.cache/simpletuner/sapiens2_dense` para targets.

Ao ativar dense anchoring, o namespace versionado de cache VAE `.dense-anchor-v1.pt` é usado automaticamente. Os latentes existentes permanecem intactos; os latentes alinhados são gerados uma vez e reutilizados.

Em GPU de 16 GB use TAE e `keep_loaded=false`. Após interrupção, targets íntegros são reutilizados e só entradas ausentes ou corrompidas são refeitas. Consulte [o guia principal](SAPIENS2_ANCHORS.md) para assets, métricas e recuperação.
