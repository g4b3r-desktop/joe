# Pesquisa: reduzir o uso de CPU durante a geração CUDA

**Data:** 28/11/2026  
**Branch:** `research/cpu-usage-reduction`  
**Escopo:** Pocket TTS local, modo NVIDIA CUDA, geração principal e janela de atalho.  
**Estado:** diagnóstico de código e pesquisa concluídos; nenhuma otimização foi ativada por padrão ou validada no hardware de destino.

## Resumo executivo

Selecionar CUDA move os módulos e os pesos do Pocket TTS para a GPU, mas não transforma o pipeline em um processo sem CPU. O Python ainda prepara o texto, agenda cada passo autoregressivo, coordena as filas de latentes e executa o worker de decodificação Mimi. O Pocket TTS mantém threads de geração e decodificação separadas; no loop autoregressivo, a decisão de EOS lê um escalar CUDA com `is_eos.item()`, que exige sincronização GPU→CPU.

Há também um ponto específico do Joe que merece ser testado primeiro: o Pocket TTS upstream define `torch.set_num_threads(1)`, mas o Joe chama `torch.set_num_threads(cpu_threads)` em cada geração. A configuração da interface tem valor padrão 2 e também é aplicada quando o dispositivo é CUDA. Portanto, o Joe pode estar substituindo o padrão de uma thread do upstream por duas threads intra-op.

**Hipótese prioritária:** testar CUDA com 1 thread intra-op, depois comparar 1 e 2 trabalhadores de síntese. Isso pode reduzir a pressão de CPU, mas o ganho e o impacto na velocidade ainda precisam ser medidos. Não há evidência para afirmar que a RTX 3060 esteja sendo subutilizada por causa de uma única função ou que uma alteração isolada resolva tudo.

## O que o código confirma

### 1. CUDA não elimina o trabalho de CPU

Em `PocketTTSService._get_model()`, o Joe chama `model.to("cuda")`. Em seguida, `generate()` chama `model.generate_audio(...)` e transfere o tensor final para RAM com `.cpu().numpy()`. A inferência dos módulos está na GPU, mas a aplicação, o controle do fluxo e a gravação do WAV continuam dependendo da CPU.

No Pocket TTS upstream:
- O modelo define `torch.set_num_threads(1)` no módulo.
- A geração cria uma thread para o decoder Mimi e outra para o loop de geração de latentes.
- O loop autoregressivo executa uma iteração por latente e consulta `is_eos.item()` para decidir quando parar.
- O texto é tokenizado/preparado antes da geração de latentes; o tokenizador é uma etapa de CPU antes de transferir os IDs para o dispositivo do embedding.

Fontes de código:
- [Pocket TTS — tts_model.py](https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/models/tts_model.py#L61)
- [Pocket TTS — geração/decoder multithread](https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/models/tts_model.py#L513-L590)
- [Pocket TTS — criação das threads](https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/models/tts_model.py#L841-L875)
- [Pocket TTS — loop autoregressivo e EOS](https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/models/tts_model.py#L965-L1007)
- [Pocket TTS — documentação GPU](https://huggingface.co/kyutai/pocket-tts/blob/main/README.md#running-on-gpu)

O próprio projeto Kyutai descreve o Pocket TTS como CPU-first e alerta que o benefício de GPU depende do hardware: o modelo é pequeno e trabalha com batch size 1. A documentação reporta resultados diferentes conforme o processador e a GPU; isso reforça a necessidade de medir no i5-2400 + RTX 3060 em vez de presumir que CUDA significa CPU quase ociosa.

### 2. O Joe configura duas threads mesmo no modo CUDA

- `src/joe/services/pocket_tts.py`: `_configure_torch()` chama `torch.set_num_threads(cpu_threads)`.
- `generate()` chama essa função independentemente de `device_preference`.
- `src/joe/app.py`: o controle `tts_cpu_threads` usa `tts_cpu_threads=2` como padrão e alimenta as tarefas CUDA também.

Isso significa que a configuração chamada **Threads da CPU** não representa um limite total para o processo Joe; ela controla as threads intra-op do PyTorch. As threads Python do modelo, Qt, tokenizador e outras bibliotecas continuam existindo.

Referências no Joe:
- [PocketTTSService — configuração de threads](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/services/pocket_tts.py#L64-L69)
- [PocketTTSService — chamada antes da geração](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/services/pocket_tts.py#L251-L252)
- [Interface — padrão de duas threads](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/app.py#L2918-L2924)

PyTorch documenta que `torch.set_num_threads` controla paralelismo intra-op e recomenda definir o valor antes de executar operações eager/JIT/autograd. `OMP_NUM_THREADS` e `MKL_NUM_THREADS` também influenciam pools de CPU; `MKL_NUM_THREADS` tem precedência sobre `OMP_NUM_THREADS` quando MKL é usado.

Fontes:
- [PyTorch: torch.set_num_threads](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html)
- [PyTorch: threading environment variables](https://docs.pytorch.org/docs/stable/threading_environment_variables.html)
- [PyTorch: environment variables](https://docs.pytorch.org/docs/stable/torch_environment_variables.html)

### 3. A leitura de CPU mostrada pelo Joe é do sistema, não só do processo

`src/joe/system_monitor.py` usa `psutil.cpu_percent(interval=None)`, que retorna a utilização global do computador. O painel não separa quanto da CPU é do processo Joe e quanto vem de outros processos. Isso pode fazer a leitura parecer atribuída integralmente ao Joe, mesmo quando há outros consumidores ativos.

Fonte: [monitor de hardware do Joe](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/system_monitor.py#L20-L45).

### 4. Dois workers aumentam o trabalho simultâneo

O paralelismo do Joe usa instâncias independentes de Pocket TTS. Cada geração do Pocket TTS ainda cria o seu próprio fluxo de geração e o worker Mimi. Com dois blocos simultâneos, o número de fluxos de controle e de chamadas CUDA em andamento aumenta. O resultado observado de maior velocidade no histórico/atalho é compatível com esse aumento de concorrência; também é esperado que a pressão de CPU possa subir.

O parâmetro `torch.set_num_threads` não limita essas threads Python a um total de uma ou duas threads. A configuração de workers paralelos é independente da configuração intra-op do PyTorch.

Fontes:
- [Joe — geração paralela](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/parallel_generation.py)
- [Joe — integração do paralelismo](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/app.py#L479-L572)
- [PyTorch — risco de oversubscription](https://docs.pytorch.org/docs/stable/notes/multiprocessing.html#cpu-oversubscription)

## Opções para reduzir CPU, em ordem de prioridade

| Prioridade | Opção | Efeito esperado | Risco / custo |
|---|---|---|---|
| P0 | Medir CPU do processo separadamente da CPU global e registrar GPU util/VRAM | Identifica se o Joe é o principal consumidor e se a GPU fica ociosa entre kernels | Baixo; é diagnóstico, não otimização |
| P1 | Testar `torch.set_num_threads(1)` no modo CUDA | Pode reduzir threads intra-op e contenção no i5-2400; alinha com o padrão do Pocket TTS | Pode reduzir throughput em operações que se beneficiem de duas threads |
| P1 | Comparar 1 vs. 2 workers CUDA | Um worker reduz inferências simultâneas e tende a diminuir a pressão total da CPU/VRAM | A velocidade de geração pode cair; os testes recentes mostraram benefício com 2 workers |
| P1 | Testar `OMP_NUM_THREADS=1` e `MKL_NUM_THREADS=1` antes de iniciar o Joe | Pode conter pools OpenMP/MKL auxiliares | Efeito depende de quais bibliotecas/ops estão ativos; não substitui `torch.set_num_threads` |
| P2 | Definir `torch.set_num_interop_threads(1)` no início do processo, antes de qualquer trabalho paralelo | Limita o pool inter-op quando operações JIT/inter-op o utilizarem | Precisa ser configurado uma única vez e muito cedo; impacto no eager inference pode ser nulo |
| P2 | Reservar CPU para a interface via afinidade/cgroup/CPUQuota | Mantém o desktop responsivo mesmo quando a geração exige CPU | Não reduz o trabalho total; limita a velocidade da inferência. `nice` muda prioridade, não cria um limite rígido |
| P3 | Reduzir sincronizações GPU→CPU no loop autoregressivo | Pode diminuir esperas e overhead de host; o `.item()` do EOS é um candidato concreto | Requer redesenhar a parada por EOS; verificar se gerar alguns passos adiante e cortar o excedente preserva áudio e duração |
| P3 | Capturar a parte estável do Flow LM com CUDA Graphs | Reduz chamadas de lançamento e overhead Python/C++/driver na CPU | Captura completa não é direta: o loop usa EOS dinâmico, `.item()`, filas e threads; precisa isolar um bloco fixo |
| P3 | Avaliar `torch.compile(mode="reduce-overhead")` em submódulos estáveis | Pode fundir operações e usar CUDA Graphs em cenários compatíveis | Compilação inicial, uso de RAM/VRAM, recompilações e fluxo dinâmico podem anular o ganho |

### Observação sobre `.item()` e CUDA Graphs

No código upstream, `is_eos.item()` converte um valor CUDA em booleano Python durante cada passo do loop autoregressivo. A documentação NVIDIA explica que ler um tensor CUDA com `.item()` para controle Python força sincronização GPU→CPU. É um custo de sincronização/latência de host; não prova sozinho que a CPU esteja ocupada em 100%.

Fontes:
- [NVIDIA — Writing Sync-Free Code](https://docs.nvidia.com/dl-cuda-graph/latest/torch-cuda-graph/sync-free-code.html)
- [PyTorch — Performance tuning: avoid CPU-GPU synchronization](https://docs.pytorch.org/tutorials/recipes/recipes/tuning_guide.html#avoid-unnecessary-cpu-gpu-synchronization)
- [PyTorch — CUDA Graphs](https://docs.pytorch.org/docs/stable/notes/cuda.html#cuda-graphs)

## O que já existe no Joe e deve ser reutilizado

O Joe já tem **Diagnosticar CUDA: Flow LM × Mimi** e `PocketTTSService.benchmark_cuda_profile()`. O perfil registra tempo de parede e CUDA Events para prefill, geração autoregressiva, atenção, FFN, FlowNet, Mimi, fila de latentes e transferência final para RAM. Isso permite separar etapas lentas, mas ainda não mede a utilização percentual do processo Joe por thread.

Antes de criar outra instrumentação dentro da aplicação, a primeira rodada deve combinar esse perfil com métricas externas do processo:
- `pidstat -t -u -p <PID_DO_JOE> 1` (instale `sysstat` se o comando não existir) para CPU por processo/thread.
- `nvidia-smi dmon -s u -d 1` para utilização e memória da GPU.
- O painel do Joe pode continuar sendo usado para RAM e CPU global, mas não deve ser interpretado como CPU exclusiva do Joe.

Fonte: [benchmark de perfil CUDA do Joe](https://github.com/g4b3r-desktop/joe/blob/main/src/joe/services/pocket_tts.py#L1252-L1263).

## Plano de experimentos recomendado

Fazer cada combinação em um processo novo, para que as configurações de thread sejam aplicadas antes da primeira inferência e não contaminadas por pools já inicializados:

1. Mesmo modelo/variante, voz, texto longo (idealmente 60–120 s de áudio), perfil de qualidade, precisão e cache.
2. Descartar 2 aquecimentos e medir pelo menos 5 gerações.
3. Cruzar **threads intra-op 1/2** com **workers CUDA 1/2**.
4. Medir média e pico de CPU do processo, CPU global, GPU util média, VRAM de pico, RAM de pico, tempo de geração e velocidade × tempo real.
5. Comparar também o WAV: duração, forma, ausência de cortes/cliques e avaliação auditiva.

**Critério inicial para aceitar uma otimização:** reduzir de forma repetível a CPU média/pico sem perder mais de 5% de velocidade nem degradar o áudio. Se a prioridade for manter o desktop responsivo, pode ser preferível aceitar uma pequena perda de velocidade em troca de menor concorrência de CPU.

## Recomendação

Começar com uma mudança experimental e reversível: **CUDA com 1 thread intra-op**, mantendo 2 workers como segundo cenário opcional. Não alterar o padrão de CPU nem desativar o paralelismo até comparar a matriz de testes. Em seguida, medir a CPU do processo por thread e o uso de GPU. Só depois vale investir em redesenhar o loop EOS ou tentar CUDA Graphs/torch.compile.

Esta branch contém pesquisa e plano de avaliação; ainda não modifica o comportamento de geração. A `main` permanece intacta.


## Benchmark reproduzível adicionado à branch

O script `scripts/benchmark_cuda_cpu_usage.py` mede as oito combinações padrão de forma isolada, cada uma em um processo Python novo:

| Threads intra-op | Threads inter-op | Workers |
|---:|---:|---:|
| 1 | 1 | 1 |
| 2 | 1 | 1 |
| 1 | 4 | 1 |
| 2 | 4 | 1 |
| 1 | 1 | 2 |
| 2 | 1 | 2 |
| 1 | 4 | 2 |
| 2 | 4 | 2 |

O teste anterior manteve inter-op em 4 em todos os cenários. A nova matriz compara 1 versus 4 para verificar se o pool inter-op contribui para o consumo ou para a velocidade. PyTorch exige configurar `torch.set_num_interop_threads()` antes do início de trabalho inter-op e permite fazê-lo uma única vez por processo; por isso cada cenário é isolado em um processo filho.

Exemplo de execução:

```bash
python scripts/benchmark_cuda_cpu_usage.py \
  --input "/caminho/para/um-texto-longo.txt" \
  --language portuguese \
  --model-variant portuguese_24l \
  --runs 3 \
  --warmups 1
```

Use um texto que resulte em pelo menos dois blocos depois da divisão (idealmente um texto que produza 60–120 segundos de áudio). O benchmark mantém a mesma divisão de texto em todas as combinações. Carregamento do modelo e aquecimentos ficam fora da medição; o tempo medido inclui geração dos blocos e junção dos WAVs.

O script define `OMP_NUM_THREADS` e `MKL_NUM_THREADS` no processo filho e configura `torch.set_num_threads()` e `torch.set_num_interop_threads()` antes de carregar o Pocket TTS. Os workers usam instâncias independentes, tal como a geração paralela do Joe. Se a segunda instância não couber na VRAM/RAM, o cenário é marcado como falha — não como ganho de performance.

Métricas recolhidas:
- CPU média, P95 e pico do processo Joe (percentual por núcleo; pode passar de 100%).
- CPU média e pico do sistema inteiro.
- Pico de RAM residente do processo.
- Utilização média/pico da GPU e pico de VRAM via `nvidia-smi`.
- Tempo, duração WAV e velocidade mediana em × tempo real para cada repetição.

Os relatórios `relatorio.md` e `resultados.json` são gravados em `reports/cuda-cpu-usage-...`. O texto de entrada não é copiado para a pasta de resultados. O benchmark não muda as preferências salvas do Joe nem ativa qualquer otimização automaticamente.

Para repetir exatamente uma configuração CUDA especial já usada no aplicativo, passe `--quantize-cuda` ou `--cuda-rope-cache` somente quando a opção correspondente estiver ativa na sua instalação. Os padrões do benchmark são CUDA FP32 sem cache RoPE, sem quantização INT8 e com os parâmetros padrão do Pocket TTS.

**Limitação conhecida:** as amostras de CPU são coletadas a cada 0,5 s e as da GPU a cada 1 s. Gerações muito curtas podem produzir poucas amostras. Para o diagnóstico mais confiável, use várias repetições e texto longo. A branch ainda não foi executada no i5-2400/RTX 3060; os valores reais precisam vir do computador de destino.
