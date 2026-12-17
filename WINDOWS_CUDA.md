# Windows CUDA egitimi

> Tarihsel not: bu adimlar eski Softmax modeline aittir. Yeni Sigmoid + yarim kare hata surumu icin CUDA kaynaklari uyarlanmadan kullanilamaz.

> Bu arsivde `src/CudaTrainer.cu` ve `src/DrawingUI.cpp` eksiktir.
> Windows derlemesi icin once bu iki dosya geri eklenmelidir.

## Gerekenler

- NVIDIA ekran karti ve guncel surucu
- NVIDIA CUDA Toolkit (`nvcc --version` calismali)
- Visual Studio 2022: `Desktop development with C++` ve CMake bilesenleri

## Derleme ve arayuzu acma

Projeyi Windows'a kopyalayip proje klasorunde PowerShell acin:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_cuda.ps1 -Run
```

Arayuz acilinca config olarak `config\digit.ini` (Rakam) veya
`config\letter.ini` (Harf) secili olmali; iki agi ayri ayri egitin. `GPU ile egit` kutusunun isaretli ve gunlukte `CUDA hazir` yazisinin
gorunur oldugunu kontrol edip `Egitimi Baslat` dugmesine basin.

Egitim sonunda proje kokunde iki tasinabilir dosya olusur:

```text
handwriting_digit.model / handwriting_digit_history.csv
handwriting_letter.model / handwriting_letter_history.csv
```

Model tahmin/feature-map agirliklarini, CSV ise epoch bazli train ve validation
loss/dogruluk degerlerini tasir.

## Mac'e aktarma

Yukaridaki iki dosyayi Mac'teki `CNN_ElYazisi_CPP` proje kokune kopyalayin.
Mac uygulamasini acin:

```bash
cd /path/to/Convolutional-Neural-Network
open "build-mac/handwriting_cnn.app"
```

Model otomatik yuklenir. Ayni klasordeki `_history.csv` dosyasi otomatik bulunur
ve epoch grafigi yeniden cizilir. Cizimden sonra `Tahmin Et` ile convolution
feature-map penceresi de normal sekilde acilir.
