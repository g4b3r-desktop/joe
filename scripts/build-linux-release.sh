#!/usr/bin/env bash
set -Eeuo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

VERSION="$(sed -n 's/^__version__ = "\(.*\)"/\1/p' src/joe/__init__.py | head -n 1)"
[[ -n "$VERSION" ]] || { echo "Não foi possível detectar a versão do Joe." >&2; exit 1; }
ARCH="$(dpkg --print-architecture)"
[[ "$ARCH" == "amd64" ]] || { echo "Build suportado inicialmente apenas em amd64 (detectado: $ARCH)." >&2; exit 2; }
command -v appimagetool >/dev/null 2>&1 || {
  echo "appimagetool é obrigatório para gerar os dois formatos (DEB e AppImage)." >&2
  exit 3
}

BUILD_DIR="${BUILD_DIR:-$ROOT_DIR/build/linux}"
DIST_DIR="${DIST_DIR:-$ROOT_DIR/dist/linux}"
VENV_DIR="${VENV_DIR:-$BUILD_DIR/venv}"
mkdir -p "$BUILD_DIR" "$DIST_DIR"
python -m venv "$VENV_DIR"
"$VENV_DIR/bin/python" -m pip install --upgrade pip wheel
"$VENV_DIR/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch
"$VENV_DIR/bin/python" -m pip install .
"$VENV_DIR/bin/python" -m pip install nuitka ordered-set zstandard

rm -rf "$BUILD_DIR/joe.dist" "$BUILD_DIR/joe.build"
"$VENV_DIR/bin/python" -m nuitka \
  --mode=standalone \
  --enable-plugin=pyside6 \
  --include-package=joe \
  --include-package=pocket_tts \
  --include-package=moondream \
  --include-package=huggingface_hub \
  --include-package=tokenizers \
  --include-package-data=joe \
  --include-qt-plugins=platforms,multimedia,audio,iconengines,imageformats \
  --assume-yes-for-downloads \
  --output-dir="$BUILD_DIR" \
  --output-filename=joe \
  src/joe/app.py

DIST_APP="$BUILD_DIR/joe.dist"
[[ -x "$DIST_APP/joe" ]] || { echo "Nuitka não produziu $DIST_APP/joe" >&2; exit 1; }

APPDIR="$BUILD_DIR/AppDir"
rm -rf "$APPDIR"
mkdir -p "$APPDIR/usr/bin" "$APPDIR/usr/lib/joe" "$APPDIR/usr/share/applications" "$APPDIR/usr/share/icons/hicolor/256x256/apps"
cp -a "$DIST_APP/." "$APPDIR/usr/lib/joe/"
cat > "$APPDIR/usr/bin/joe" <<'WRAPPER'
#!/usr/bin/env bash
HERE="$(cd "$(dirname "$0")/.." && pwd)"
exec "$HERE/lib/joe/joe" "$@"
WRAPPER
chmod 755 "$APPDIR/usr/bin/joe"
cp src/joe/resources/joe.png "$APPDIR/usr/share/icons/hicolor/256x256/apps/joe.png"
cat > "$APPDIR/usr/share/applications/joe-audio-studio.desktop" <<'DESKTOP'
[Desktop Entry]
Type=Application
Name=Joe Audio Studio
Comment=Estúdio local de texto para áudio e transcrição
Exec=joe
Icon=joe
Categories=AudioVideo;Audio;
Terminal=false
DESKTOP
cat > "$APPDIR/AppRun" <<'APPRUN'
#!/usr/bin/env bash
HERE="$(dirname "$(readlink -f "$0")")"
export JOE_PACKAGED=1
export PATH="$HERE/usr/bin:$PATH"
exec "$HERE/usr/bin/joe" "$@"
APPRUN
chmod 755 "$APPDIR/AppRun"
cp "$APPDIR/usr/share/applications/joe-audio-studio.desktop" "$APPDIR/joe-audio-studio.desktop"
cp src/joe/resources/joe.png "$APPDIR/joe.png"

DEB_ROOT="$BUILD_DIR/deb-root"
rm -rf "$DEB_ROOT"
mkdir -p "$DEB_ROOT/opt/joe" "$DEB_ROOT/usr/bin" "$DEB_ROOT/usr/share/applications" "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps" "$DEB_ROOT/DEBIAN"
cp -a "$DIST_APP/." "$DEB_ROOT/opt/joe/"
cat > "$DEB_ROOT/usr/bin/joe" <<'WRAPPER'
#!/usr/bin/env bash
export JOE_PACKAGED=1
exec /opt/joe/joe "$@"
WRAPPER
chmod 755 "$DEB_ROOT/usr/bin/joe"
cp src/joe/resources/joe.png "$DEB_ROOT/usr/share/icons/hicolor/256x256/apps/joe.png"
cp "$APPDIR/usr/share/applications/joe-audio-studio.desktop" "$DEB_ROOT/usr/share/applications/joe-audio-studio.desktop"
cat > "$DEB_ROOT/DEBIAN/control" <<CONTROL
Package: joe-audio-studio
Version: $VERSION
Section: sound
Priority: optional
Architecture: amd64
Maintainer: Joe Audio Studio contributors
Description: Estúdio local de texto para áudio e transcrição
 Aplicativo desktop local com síntese de voz e transcrição.
CONTROL

DEB_PATH="$DIST_DIR/joe-audio-studio_${VERSION}_amd64.deb"
APPIMAGE_PATH="$DIST_DIR/joe-audio-studio-${VERSION}-x86_64.AppImage"
rm -f "$DEB_PATH" "$APPIMAGE_PATH"
dpkg-deb --root-owner-group --build "$DEB_ROOT" "$DEB_PATH"
APPIMAGE_EXTRACT_AND_RUN=1 ARCH=x86_64 appimagetool "$APPDIR" "$APPIMAGE_PATH"

# Fail the build if either deliverable is missing or empty.
test -s "$DEB_PATH"
test -s "$APPIMAGE_PATH"
dpkg-deb --info "$DEB_PATH" >/dev/null
file "$APPIMAGE_PATH"
echo "Pacotes criados em: $DIST_DIR"
