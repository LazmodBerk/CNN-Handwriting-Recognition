#!/bin/zsh
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BUILD_DIR="$PROJECT_DIR/build-mac"
APP_DIR="$BUILD_DIR/handwriting_cnn.app"
MACOS_DIR="$APP_DIR/Contents/MacOS"
CXX_COMPILER="${CXX:-clang++}"

mkdir -p "$MACOS_DIR" "$APP_DIR/Contents/Resources"

CORE_SOURCES=(
  "$PROJECT_DIR/src/Architecture.cpp"
  "$PROJECT_DIR/src/AppConfig.cpp"
  "$PROJECT_DIR/src/CNN.cpp"
  "$PROJECT_DIR/src/ConvolutionLayer.cpp"
  "$PROJECT_DIR/src/DatasetLoader.cpp"
  "$PROJECT_DIR/src/FeatureMapExporter.cpp"
  "$PROJECT_DIR/src/FullyConnectedLayer.cpp"
  "$PROJECT_DIR/src/MaxPoolingLayer.cpp"
  "$PROJECT_DIR/src/Preprocessing.cpp"
  "$PROJECT_DIR/src/ReLULayer.cpp"
  "$PROJECT_DIR/src/Trainer.cpp"
  "$PROJECT_DIR/src/TrainingHistory.cpp"
  "$PROJECT_DIR/src/CudaTrainerStub.cpp"
)

echo "[1/3] Mac uygulamasi derleniyor..."
"$CXX_COMPILER" -std=c++17 -O3 -mcpu=native -ffast-math -pthread -fobjc-arc -Wall -Wextra -Wpedantic \
  -I"$PROJECT_DIR/include" \
  "${CORE_SOURCES[@]}" \
  "$PROJECT_DIR/src/DrawingUIMac.mm" \
  "$PROJECT_DIR/src/main.cpp" \
  -framework Cocoa \
  -o "$MACOS_DIR/handwriting_cnn"

cp "$PROJECT_DIR/macos/Info.plist.in" "$APP_DIR/Contents/Info.plist"
plutil -lint "$APP_DIR/Contents/Info.plist" >/dev/null

echo "[2/3] Testler derleniyor..."
"$CXX_COMPILER" -std=c++17 -O3 -mcpu=native -ffast-math -pthread -Wall -Wextra -Wpedantic \
  -I"$PROJECT_DIR/include" \
  "${CORE_SOURCES[@]}" \
  "$PROJECT_DIR/tests/tests.cpp" \
  -o "$BUILD_DIR/handwriting_tests"

echo "[3/3] Testler calistiriliyor..."
"$BUILD_DIR/handwriting_tests"

echo
echo "Derleme tamamlandi. Uygulamayi acmak icin:"
echo "open \"$APP_DIR\""
