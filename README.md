# CNN El Yazisi Tanima (C++17)

Bu proje 28x28 gri tonlamali girdiler icin, kutuphane kullanmadan elle yazilmis
3 convolution katmanli bir CNN'dir. Eski FCN projesi ve Darknet klasoru
degistirilmemistir.

## Bellek kurali

CNN katmanlarindaki sayisal veriler `float*`,
pooling indeksleri ve etiketler `int*` ile tutulur. FC agirlik yerlesimi
`weights[output * inputCount + input]`, convolution yerlesimi ise
`weights[((outputChannel * inputChannels + inputChannel) * kernel + ky) * kernel + kx]`
seklindedir. Feature map yerlesimi CHW'dir:

```
index = (channel * height + row) * width + column
```

Her `new[]` tahsisinin sahibi ilgili sinif olup destructor'da `delete[]` edilir.
Rakam ve harf icin iki bagimsiz CNN+FCN nesnesi vardir; her biri kendi
config, model ve history dosyasiyla ornek basina SGD ile egitilir. Dogrulama ve test icin
bagimsiz model kopyalari kullanilir.

## Mimari

Rakam ve harf icin birbirinden **tamamen bagimsiz iki ag** vardir; hicbir
agirlik paylasilmaz. Her ag asagidaki yapidadir (filtre/noron sayilari ilgili
config dosyasindan ayri ayri ayarlanir):

- Conv(16, 3x3, pad 1) + ReLU
- MaxPool(2x2)
- Conv(32, 3x3, pad 1) + ReLU
- MaxPool(2x2)
- Conv(64, 3x3, pad 1) + ReLU
- Flatten: 3136
- FC 128 + sigmoid
- Cikis FC + sigmoid: rakam agi icin 10, harf agi icin 26 cikis
- Yarim kare hata: E = 0.5 * sum((o - d)^2)

Convolution ve ReLU ayri katman siniflaridir. Forward, backward, convolution
kernel/bias gradyanlari, ReLU backward, max-pool backward ve
ornek basina SGD tamamen C++ kodudur.

## Veri durumu

MNIST ve resmi NIST EMNIST Letters veri setleri egitim icin gereklidir; ham
IDX dosyalari repository disinda tutulur. Indirme kaynaklari ve dosya yollari
[`data/SOURCES.md`](data/SOURCES.md) dosyasindadir. Yapilandirmalar
`config/digit.ini` (MNIST, 10 sinif) ve `config/letter.ini` (EMNIST Letters,
26 sinif) dosyalaridir; her biri kendi CNN+FCN agini tanimlar.
EMNIST goruntulerine gerekli transpoz yonelim duzeltmesi yukleme sirasinda uygulanir.
Eski yonelim koduyla egitilmis modeller icin cizim arayuzu rakam ve harf
olasiklarini iki uygun yonelimden otomatik birlestirir; yeni modeller duzeltilmis
dik harflerle egitilir.

Her veri setinin (rakam icin MNIST, harf icin EMNIST Letters) train ve resmi
test dosyalari ayri ayri birlestirilir, sabit seed ile karistirilir ve
egitim/validation/test olarak %80/%10/%10 ayrilir. Her ag yalnizca kendi
veri setiyle egitilir. Sigmoid skorlari bagimsizdir; toplamlari 1 olmak zorunda degildir.
Loss, agin tum cikislari uzerinden hesaplanir. Her FC backward,
gelen turevi o*(1-o) ile carpar; CNN ilk turev olarak o-d verir.
FC agirliklari Xavier normal ile, convolution agirliklari He ile baslatilir.

IDX kaynaklari config dosyasina birden fazla `train_source` satiri olarak
eklenebilir. EMNIST icin label base ve yonelim duzeltmesi desteklenir.

## Derleme

### macOS

Terminal'de komutlari sirasiyla calistirin:

```bash
cd /path/to/Convolutional-Neural-Network
chmod +x scripts/build_macos.sh
./scripts/build_macos.sh
open "build-mac/handwriting_cnn.app"
```

Bu betik macOS'un `clang++` derleyicisini kullanir; Homebrew veya CMake kurmaniz
gerekmez. `clang++` bulunamazsa once bir kez `xcode-select --install` calistirin.
Uygulama acildiginda config ve model yollari otomatik doldurulur.

Mac arayuzunde kullanim sirasi:

1. `Egitimi Baslat` dugmesine basin.
2. Her epoch tamamlandikca train/validation loss grafigi, dogruluklar, ilerleme
   cubugu ve egitim gunlugu otomatik guncellenir.
3. Gerektiginde `Egitimi Durdur` dugmesiyle ornek sinirinda guvenli durdurun.
4. Egitim tamamlaninca model otomatik kaydedilir ve yuklenir.
5. Siyah alana karakteri cizin; `Rakam` veya `Harf` cikis basligini secin.
6. `Tahmin Et` dugmesine basin. Tahminle birlikte `CONV1 + RELU`,
   `CONV2 + RELU` ve `CONV3 + RELU` haritalarini yan yana gosteren ayri pencere
   otomatik acilir.

Feature-map penceresindeki her kutucuk bir filtrenin aktivasyonudur. Beyaz
alanlar filtrenin girdinin o bolgesine guclu cevap verdigini, siyah alanlar
zayif veya sifir ReLU aktivasyonunu gosterir.

### Windows NVIDIA CUDA ile tam egitim (kaynaklar eksik)

> Bu arsivde `src/CudaTrainer.cu` ve `src/DrawingUI.cpp` bulunmuyor.
> Asagidaki Windows adimlari bu iki kaynak geri eklendikten sonra gecerlidir.
> Mevcut arsiv macOS uygulamasi ve CPU cekirdek kodunu icerir.


Proje klasorunu tum `src`, `include`, `config`, `data`, `scripts` ve `tests`
klasorleriyle Windows bilgisayara kopyalayin. Visual Studio 2022 C++ araclari ve
CUDA Toolkit kurulu PowerShell'de:

```powershell
powershell -ExecutionPolicy Bypass -File .\scripts\build_windows_cuda.ps1 -Run
```

Arayuzde `GPU ile egit` secili oldugunda secili ag CUDA'da egitilir. Egitim sonunda modelle birlikte
`handwriting_digit_history.csv` ve `handwriting_letter_history.csv` yazilir. Ayrintili aktarim adimlari
`WINDOWS_CUDA.md` dosyasindadir.

## Config ve model secimi

Egitim config dosyalari (her ag icin ayri):

```text
config/digit.ini
config/letter.ini
```

Hizli arayuz/feature-map denemesi icin `config/digit_quick.ini` ve
`config/letter_quick.ini` vardir. Quick config her ag icin 2.500 ornek ve 3 epoch
kullanir. Tam config rakam icin 70.000, harf icin 145.600 ornek ve 10 epoch
kullanir; nihai dogruluk icin tam, hizli deneme icin quick secilir.

Arayuz bunu otomatik secer; normal kullanimda config secmeniz gerekmez. Config
alani bos veya yanlissa `Sec...` dugmesine basin, proje klasorundeki `config`
klasorunu acin ve `digit.ini` veya `letter.ini` dosyasini secin. Rakam/Harf
secimi degisince config ve model alanlari o agin yoluna gecer.

Model yollari proje kokundeki su dosyalardir:

```text
handwriting_digit.model
handwriting_letter.model
```

Iki ag da bulunuyorsa acilista yuklenir. `Egitimi Baslat` o an secili agi
(Rakam veya Harf) config'ine gore egitir, ilgili yola kaydeder ve yukler.
Tum agi komut satirindan egitmek icin `handwriting_cnn train-all` rakam ve
sonra harf agini sirayla egitir. Elle yuklemek gerekirse model
alanina bu yolu yazip `Yukle` dugmesine basin.

Modelin yaninda `*_history.csv` (ornegin `handwriting_digit_history.csv`) varsa Mac arayuzu dosyayi
otomatik yukler ve Windows'taki epoch loss grafigini yeniden olusturur.

Her ag kendi Conv ve FC katmanlarini ogrenir. `Rakam` secildiginde rakam agi,
`Harf` secildiginde harf agi kullanilir. Cizim 28x28 girdiye donusturulur ve
tahmin sonrasinda secili agin feature map penceresi otomatik acilir.

## Darknet referansi

Yerel `darknet-master` kopyasindaki `convolutional_layer.c`,
`connected_layer.c`, `maxpool_layer.c`, `activations.c` ve `network.c`
dosyalarinin forward/backward, duz bellek ve pooling-index yaklasimlari
incelendi. Darknet kaynak dosyalari projeye baglanmadi veya kopyalanmadi.
Yerel kopyadaki lisans Darknet'i public domain olarak tanimliyor.
## CPU egitimi ve degerlendirme

Her egitim ornegi icin gradyanlar sifirlanir; forward, backward ve SGD adimi
sirayla uygulanir. Agirliklar her ornekten sonra guncellenir. Her ag
kendi agirliklarini kendi veri setiyle gunceller.
`cpu_threads` dogrulamadaki paralel degerlendirmeyi ayarlar; `0` otomatik secimdir.
Test islemi otomatik thread sayisini kullanir.

Model dosyalari HWCNN04 basligi kullanir; eski Softmax (HWCNN01/02) ve eski
ortak govdeli (HWCNN03) dosyalari reddedilir, aglar yeniden egitilmelidir.
Tam egitim `handwriting_digit.*` ve `handwriting_letter.*`, quick egitim
`*_quick.*` dosyalarina kaydedilir. Skorlar olasilik degildir. CUDA kaynaklari mevcut degildir ve
Sigmoid egitimine uyarlanmis bir CUDA backend'i bu surumde yoktur.

Arayuz yuzdeleri secili basliktaki tum sigmoid skorlarinin (10 rakam veya
26 harf) toplamina bolunerek hesaplanir. Tum basligin normalize edilmis
paylari yuvarlama oncesinde %100 eder; gosterilen Top-3 toplami %100 olmak
zorunda degildir. Softmax uygulanmaz. Bunlar kalibre sinif olasiliklari
degildir; model, egitim ve test hesaplari degismez.
