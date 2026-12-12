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
Egitim tek CNN nesnesiyle ornek basina SGD uygular. Dogrulama ve test icin
bagimsiz model kopyalari kullanilir.

## Mimari

- Conv(16, 3x3, pad 1) + ReLU
- MaxPool(2x2)
- Conv(32, 3x3, pad 1) + ReLU
- MaxPool(2x2)
- Conv(64, 3x3, pad 1) + ReLU
- Flatten: 3136
- Ortak FC 128 + sigmoid
- Rakam basligi: ayri FC 10 + sigmoid
- Harf basligi: ayri FC 26 + sigmoid
- Yarim kare hata: E = 0.5 * sum((o - d)^2)

Convolution ve ReLU ayri katman siniflaridir. Forward, backward, convolution
kernel/bias gradyanlari, ReLU backward, max-pool backward ve
ornek basina SGD tamamen C++ kodudur.

## Veri durumu

MNIST ve resmi NIST EMNIST Letters veri setleri egitim icin gereklidir; ham
IDX dosyalari repository disinda tutulur. Indirme kaynaklari ve dosya yollari
[`data/SOURCES.md`](data/SOURCES.md) dosyasindadir. Yeni ana yapilandirma
`config/mnist_emnist_shared_heads.ini` dosyasidir. Conv1, Conv2, Conv3 ve ilk
dense katman ortaktir; son kisimda rakamlar icin 10 cikisli, harfler icin 26
cikisli iki ayri dense/sigmoid basligi bulunur.
EMNIST goruntulerine gerekli transpoz yonelim duzeltmesi yukleme sirasinda uygulanir.
Eski yonelim koduyla egitilmis modeller icin cizim arayuzu rakam ve harf
olasiklarini iki uygun yonelimden otomatik birlestirir; yeni modeller duzeltilmis
dik harflerle egitilir.

Her iki veri setinin train ve resmi test dosyalari once birlestirilir, sabit seed
ile karistirilir ve egitim/validation/test olarak %80/%10/%10 ayrilir. Rakam ve
harf ornekleri ortak feature extractor'u egitir; yalnizca ornegin ait oldugu
cikis basligina loss ve gradient uygulanir. Sigmoid skorlari bagimsizdir; toplamlari 1 olmak zorunda degildir.
Loss yalnizca gercek etikete ait baslikta hesaplanir. Her FC backward,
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

Arayuzde `GPU ile egit` secili oldugunda ortak convolution govdesi ve ayri 10/26
cikis basliklari CUDA'da egitilir. Egitim sonunda modelle birlikte
`handwriting_shared_heads_sigmoid_history.csv` yazilir. Ayrintili aktarim adimlari
`WINDOWS_CUDA.md` dosyasindadir.

## Config ve model secimi

Ana egitim config dosyasi:

```text
config/mnist_emnist_shared_heads.ini
```

Hizli arayuz/feature-map denemesi icin ikinci bir config vardir:

```text
config/mnist_emnist_quick.ini
```

Quick config 5.000 dengeli ornek ve 3 epoch kullanir. Tam config 215.600 ornek
ve 10 epoch kullanir; nihai dogruluk icin tam, hizli deneme icin quick secilir.

Arayuz bunu otomatik secer; normal kullanimda config secmeniz gerekmez. Config
alani bos veya yanlissa `Sec...` dugmesine basin, proje klasorundeki `config`
klasorunu acin ve `mnist_emnist_shared_heads.ini` dosyasini secin.

Model yolu da otomatik olarak proje kokundeki su dosyayi gosterir:

```text
handwriting_shared_heads_sigmoid.model
```

Bu dosya ilk acilista henuz mevcut olmayabilir; bu normaldir. `Egitimi Baslat`
ile egitim tamamlandiginda model bu yola kaydedilir ve otomatik yuklenir. Daha
sonraki acilislarda kayitli model otomatik bulunur. Elle yuklemek gerekirse model
alanina bu yolu yazip `Yukle` dugmesine basin.

Modelin yaninda `handwriting_shared_heads_sigmoid_history.csv` varsa Mac arayuzu dosyayi
otomatik yukler ve Windows'taki epoch loss grafigini yeniden olusturur.

Model tek egitim islemiyle ortak convolution govdesini ve iki cikis basligini
ogrenir. `Rakam` secildiginde 10'lu baslik, `Harf` secildiginde 26'li baslik
kullanilir. Cizim 28x28 girdiye donusturulur ve tahmin sonrasinda ortak feature
map penceresi otomatik acilir.

## Darknet referansi

Yerel `darknet-master` kopyasindaki `convolutional_layer.c`,
`connected_layer.c`, `maxpool_layer.c`, `activations.c` ve `network.c`
dosyalarinin forward/backward, duz bellek ve pooling-index yaklasimlari
incelendi. Darknet kaynak dosyalari projeye baglanmadi veya kopyalanmadi.
Yerel kopyadaki lisans Darknet'i public domain olarak tanimliyor.
## CPU egitimi ve degerlendirme

Her egitim ornegi icin gradyanlar sifirlanir; forward, backward ve SGD adimi
sirayla uygulanir. Agirliklar her ornekten sonra guncellenir. Rakam/harf
basliklarindan yalnizca gercek etikete ait baslik ve ortak katmanlar guncellenir.
`cpu_threads` dogrulamadaki paralel degerlendirmeyi ayarlar; `0` otomatik secimdir.
Test islemi otomatik thread sayisini kullanir.

Depodaki eski `handwriting_shared_heads.model` ve `_history.csv` Softmax
surumune aittir; yeni model HWCNN03 basligi kullanir ve HWCNN01/02 dosyalarini
reddeder. Quick ve tam egitim yeni `_sigmoid` dosyalarina kaydedilir. Eski
model/CSV korunur. Yeni skorlar olasilik degildir; yeni dogruluk ve kayip
ancak yeniden egitimle olculebilir. CUDA kaynaklari mevcut degildir ve
Sigmoid egitimine uyarlanmis bir CUDA backend'i bu surumde yoktur.

Arayuz yuzdeleri secili basliktaki tum sigmoid skorlarinin (10 rakam veya
26 harf) toplamina bolunerek hesaplanir. Tum basligin normalize edilmis
paylari yuvarlama oncesinde %100 eder; gosterilen Top-3 toplami %100 olmak
zorunda degildir. Softmax uygulanmaz. Bunlar kalibre sinif olasiliklari
degildir; model, egitim ve test hesaplari degismez.
