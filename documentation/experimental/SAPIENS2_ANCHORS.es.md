# Anclajes Sapiens2 1B

Los anclajes Sapiens2 añaden supervisión humana opcional al entrenamiento PEFT. El anclaje de identidad usa `facebook/sapiens2-pretrain-1b`; los anclajes densos rotan pose, segmentación, normales, pointmap y matting con los cinco modelos oficiales 1B.

Una tarea densa se ejecuta cada ocho pasos reales del optimizador, en orden fijo. Si coincide con identidad, identidad tiene prioridad y la tarea densa se aplaza un paso sin perderse. El estado se guarda en el checkpoint.

Antes del entrenamiento, el preflight reproduce exactamente resize/crop, carga una imagen a la vez, mantiene un solo teacher y escribe Safetensors atómicos con checksum. Los nombres y rutas privadas sólo aparecen como hashes. Los modelos van a `~/.cache/huggingface/hub`; los targets a `~/.cache/simpletuner/sapiens2_dense`, salvo rutas configuradas.

Al activar dense anchoring se usa automáticamente el namespace VAE versionado `.dense-anchor-v1.pt`. Los latentes anteriores no se modifican; los latentes alineados se generan una vez y se reutilizan.

En GPU de 16 GB use TAE y mantenga `keep_loaded=false`. Los tensores guardados del teacher pasan a CPU durante autograd. Una interrupción reutiliza targets completos y reconstruye sólo entradas ausentes o corruptas.

Consulte [la guía principal](SAPIENS2_ANCHORS.md) para la tabla de assets, métricas, recuperación y diagnóstico. Los nombres de opciones y los repositorios fijados son idénticos en todos los idiomas.
