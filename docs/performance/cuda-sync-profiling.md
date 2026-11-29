# Perfil de sincronização CPU–CUDA do Pocket TTS

O script `scripts/profile_cuda_sync.py` é um diagnóstico isolado para investigar por que a CPU continua ativa durante a geração com CUDA. Ele não altera o serviço normal nem modifica o critério de parada por EOS.

## Execução recomendada

Use o mesmo texto e a mesma configuração que produziram o melhor resultado no benchmark:

```bash
python scripts/profile_cuda_sync.py \
  --input TEST.txt \
  --language portuguese \
  --model-variant portuguese_24l \
  --threads 1 \
  --interop-threads 4 \
  --workers 2 \
  --warmups 2
```

O processo prepara duas instâncias independentes, aquece cada uma duas vezes e perfila um lote de dois blocos em paralelo. A divisão usa o mesmo limite padrão de 280 caracteres do benchmark de CPU.

## Arquivos gerados

- `pocket-tts-cuda-trace.json`: trace CPU/CUDA no formato Chrome/Perfetto.
- `relatorio.md`: operações mais demoradas e candidatos a sincronização.
- `resultados.json`: métricas estruturadas para comparação.

Por padrão, os arquivos ficam em `reports/cuda-sync-profile-AAAAmmdd-HHMMSS/`. O trace pode ser aberto no visualizador Perfetto ou no visualizador de traces do Chrome.

## Atribuição das operações à origem no código

Para identificar quais chamadas do Flow LM ou do Mimi geram a maior parte dos kernels, repita com `--with-stack --record-shapes`. O profiler habilita `with_stack=True` e `record_shapes=True` e grava `operator-stacks.txt`, agrupando operadores PyTorch por até cinco níveis de pilha e ordenando por tempo próprio de CPU. Isso aumenta o overhead e o tamanho dos arquivos; use essa execução apenas para atribuição, não para medir velocidade.

## O que observar

1. `aten::item` e `aten::_local_scalar_dense`: conversões de tensores em escalares Python.
2. `cudaStreamSynchronize`, `cudaEventSynchronize` e `cudaDeviceSynchronize`: esperas explícitas no caminho CUDA.
3. Intervalos vazios nas faixas da GPU enquanto há trabalho ativo na CPU.
4. Duração e frequência dos kernels lançados pelo Flow LM e pelo decoder Mimi.

A documentação PyTorch explica que `torch.profiler.profile` pode coletar atividades CPU e CUDA e exportar a linha do tempo em Chrome JSON. As orientações de performance também listam `cuda_tensor.item()` e transferências CUDA→CPU entre as operações que podem provocar sincronização. Isso torna o trace útil para investigar a hipótese, mas não prova antecipadamente que esse seja o gargalo dominante.

## Limitações e segurança

- O profiler acrescenta overhead. Não compare sua duração diretamente com os números do benchmark de velocidade.
- O trace é feito com dois blocos simultâneos, não com todos os nove blocos do arquivo. Isso isola a concorrência de dois workers e reduz o tamanho do trace.
- A presença de `aten::item` no resumo confirma a operação, mas a linha do tempo é necessária para avaliar o impacto real.
- `operator-stacks.txt` ajuda a localizar os operadores PyTorch que estão lançando trabalho, mas o trace continua sendo necessário para relacionar os operadores aos kernels e às esperas da GPU.
- A ausência de um evento no resumo não prova ausência de sincronização; confira se a versão instalada do PyTorch/CUPTI registrou as atividades esperadas.
- Não remova `is_eos.item()` nem substitua a parada dinâmica por EOS sem um experimento separado que compare conteúdo, duração, cortes, qualidade auditiva e velocidade.

O script usa CUDA FP32, sem quantização INT8 e sem cache RoPE, a menos que essas opções sejam explicitamente habilitadas.
