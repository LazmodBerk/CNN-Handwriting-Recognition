# Veri kaynaklari

Ham veri setleri GitHub repository'sine dahil degildir. Egitimden once asagidaki
kaynaklardan indirip .gz dosyalarini acin. Mevcut model ile tahmin icin yeniden
egitim gerekmez.

## MNIST

Kaynak: https://storage.googleapis.com/cvdf-datasets/mnist/

- Egitim: 60.000 adet 28x28 goruntu ve etiket
- Test: 10.000 adet 28x28 goruntu ve etiket

Gerekli acilmis IDX dosyalari:

```
data/mnist/train-images-idx3-ubyte
data/mnist/train-labels-idx1-ubyte
data/mnist/t10k-images-idx3-ubyte
data/mnist/t10k-labels-idx1-ubyte
```

## EMNIST Letters

Resmi kaynak: https://www.nist.gov/itl/products-and-services/emnist-dataset
Resmi arsiv: https://biometrics.nist.gov/cs_links/EMNIST/gzip.zip

- Egitim: 124.800 adet 28x28 goruntu ve etiket
- Test: 20.800 adet 28x28 goruntu ve etiket
- Kaynak etiketleri: 1..26; ASCII eslemesi A/a..Z/z

Gerekli acilmis IDX dosyalari:

```
data/emnist/gzip/emnist-letters-train-images-idx3-ubyte
data/emnist/gzip/emnist-letters-train-labels-idx1-ubyte
data/emnist/gzip/emnist-letters-test-images-idx3-ubyte
data/emnist/gzip/emnist-letters-test-labels-idx1-ubyte
```

MNIST ve EMNIST Letters ortak convolution govdesini egitir. Son katmanda MNIST
icin 10 cikisli ve EMNIST icin 26 cikisli iki ayri dense/softmax basligi vardir.
