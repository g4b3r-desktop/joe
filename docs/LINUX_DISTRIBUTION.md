# Distribuição Linux

Este documento descreve o empacotamento inicial do Joe Audio Studio para Linux
x86_64 (amd64), com Ubuntu 22.04 como baseline de build.

## Formatos

- **DEB**: instala o aplicativo em `/opt/joe` e disponibiliza o comando
  `joe` em `/usr/bin/joe`.
- **AppImage**: executa a partir de um AppDir autocontido, sem instalar o
  aplicativo no sistema.

O build usa Nuitka em modo **standalone**. O modo onefile foi evitado porque
extrai arquivos temporários a cada execução e pode aumentar o tempo de abertura.
O script exige `appimagetool`; não considera o build completo caso apenas o
DEB seja criado.

## Requisitos

Ubuntu 22.04 x86_64, Python 3.11, compilador C/C++, patchelf, dpkg-deb,
appimagetool e bibliotecas de runtime Qt/X11/áudio.

## Build

```bash
sudo apt-get update
sudo apt-get install -y build-essential patchelf dpkg-dev libegl1 libgl1 \
  libxkbcommon0 libxkbcommon-x11-0 libxcb-cursor0 libasound2 libpulse0 libsndfile1
# Baixe o appimagetool x86_64 e disponibilize-o no PATH.
bash scripts/build-linux-release.sh
```

Os artefatos são gravados em `dist/linux/`. O script cria um ambiente virtual
isolado e instala PyTorch CPU. Uma distribuição CUDA deverá ser um pacote
separado; drivers NVIDIA não devem ser incorporados.

## Cache de modelos

Os modelos e vozes não são incluídos nos pacotes. São baixados sob demanda e
armazenados fora de `/opt` e do AppImage:

- Padrão: `$XDG_CACHE_HOME/joe-audio-studio/huggingface`
- Sem `XDG_CACHE_HOME`: `~/.cache/joe-audio-studio/huggingface`
- Override: `JOE_MODEL_CACHE=/caminho/gravavel`

Execuções diretamente do checkout continuam usando `.models/huggingface`.
A descoberta de modelos mantém os caminhos Hugging Face tradicionais para
reaproveitar downloads já existentes.

## Limitações e validação necessária

- Primeiro alvo: x86_64/amd64. ARM64 não está incluído.
- Build padrão usa PyTorch CPU e não instala driver NVIDIA.
- O primeiro uso de um modelo pode baixar pesos. O pacote pode ser grande por
  causa do PyTorch e do Qt.
- A validação automatizada verifica o conteúdo do DEB e a extração do AppImage.
  Ela não substitui a instalação e execução em máquinas virtuais limpas.
- A lista real de bibliotecas compartilhadas deve ser validada em instalações
  limpas; a criação do pacote, sozinha, não prova compatibilidade universal.
- Nuitka não garante uma abertura significativamente mais rápida. Meça
  inicialização a frio e a quente, pois PyTorch e Qt continuam sendo fatores
  importantes.

## Checklist antes de publicar

1. Executar a suíte completa de testes.
2. Gerar DEB e AppImage em Ubuntu 22.04 x86_64.
3. Confirmar a estrutura do DEB e extrair o AppImage em CI.
4. Instalar o DEB em VM limpa e iniciar pelo menu e terminal.
5. Executar o AppImage em VM sem Python de desenvolvimento.
6. Testar reprodução, TTS CPU, download/cache do modelo e transcrição.
7. Comparar tempo de abertura com a execução Python atual.
