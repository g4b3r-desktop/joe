# Perfil CUDA — Pocket TTS

O script `scripts/profile_cuda_sync.py` investiga os operadores PyTorch, o lançamento de kernels CUDA e as sincronizações CPU↔GPU. Ele não modifica o serviço normal nem o critério de parada EOS.

## Janela curta por padrão

O perfilador agora limita cada bloco a **40 caracteres por worker**, em vez de perfilar blocos de 280 caracteres. Com dois workers, coleta somente os dois primeiros blocos curtos em paralelo. Isso reduz o número de passos autoregressivos e o tamanho dos dados coletados.

O limite pode ser aumentado explicitamente:

```bash
python scripts/profile_cuda_sync.py --input TEST.txt --max-chars-per-chunk 120
```

O profiling sempre acrescenta overhead; seus tempos não são benchmark de velocidade.

## Três modos independentes

### 1. Linha do tempo leve

Captura atividades CPU/CUDA, sem pilhas nem formatos de tensores. Exporta o trace Chrome/Perfetto da janela curta:

```bash
python scripts/profile_cuda_sync.py \
  --input TEST.txt \
  --language portuguese \
  --model-variant portuguese_24l \
  --threads 1 --interop-threads 4 --workers 2 \
  --warmups 2 \
  --profile-mode timeline
```

Gera `pocket-tts-cuda-trace.json`, `relatorio.md` e `resultados.json`.

### 2. Pilhas de chamadas

Ativa somente `with_stack=True`; não exporta o trace gigante por padrão. Gera `operator-stacks.txt` agrupado por até cinco níveis de pilha:

```bash
python scripts/profile_cuda_sync.py \
  --input TEST.txt \
  --language portuguese \
  --model-variant portuguese_24l \
  --threads 1 --interop-threads 4 --workers 2 \
  --warmups 2 \
  --profile-mode stacks
```

### 3. Formatos dos tensores

Ativa somente `record_shapes=True` e gera `operator-shapes.txt`, agrupado por formato de entrada:

```bash
python scripts/profile_cuda_sync.py \
  --input TEST.txt \
  --language portuguese \
  --model-variant portuguese_24l \
  --threads 1 --interop-threads 4 --workers 2 \
  --warmups 2 \
  --profile-mode shapes
```

### Coleta combinada (mais pesada)

Use `--profile-mode combined` somente quando precisar correlacionar pilhas e formatos na mesma execução. Mesmo nessa opção, o trace Chrome não é exportado automaticamente.

Para exportar também o trace em qualquer modo, acrescente `--export-trace`. Isso aumenta o uso de disco e memória; prefira a linha do tempo separada quando precisar inspecionar eventos no Perfetto.

As opções antigas `--with-stack` e `--record-shapes` continuam aceitas como compatibilidade. Quando usadas sem `--profile-mode`, selecionam o modo stacks, shapes ou combined conforme os flags informados.

## Interpretação

- `cudaLaunchKernel`: custo de despacho do driver/runtime no host; compare chamadas e tempo próprio de CPU.
- `aten::item` e `aten::_local_scalar_dense`: candidatos a leituras escalares que podem sincronizar CUDA.
- `cudaStreamSynchronize`, `cudaEventSynchronize` e `cudaDeviceSynchronize`: esperas explícitas no caminho CUDA.
- `cudaMemcpyAsync` pode ser transferência legítima; muitas chamadas não provam, isoladamente, um gargalo.
- O trace do modo timeline permite ver os intervalos entre kernels e a relação entre faixas CPU/GPU.
- Ausência de um evento no resumo não prova ausência de sincronização; a cobertura depende da versão do PyTorch/CUPTI e dos workers internos.

**Não remova `is_eos.item()` com base apenas no perfil.** Uma alteração no critério de parada exige teste separado de duração, texto, cortes e qualidade auditiva do WAV.

O padrão continua CUDA FP32, sem quantização INT8 e sem cache RoPE, salvo quando habilitados explicitamente.
