# Nesne Tespit ve Takip Sistemi

Bu proje, video görüntü dizilerinde hareketli nesneleri tespit etmek ve takip etmek için OpenCV kullanarak geliştirilmiş bir görüntü işleme sistemidir.

## 📋 Proje Açıklaması

Sistem, background subtraction (arka plan çıkarma) tekniği kullanarak video karelerinde hareketli nesneleri tespit eder ve takip eder. Özellikle ilk birkaç frame'den arka plan modeli oluşturularak, sonraki frame'lerdeki hareketli objeler başarılı bir şekilde belirlenir.

## 🎯 Uygulanan Metodlar

### 1. **Background Average (Arka Plan Ortalaması)**
- İlk 5 frame'den arka plan modeli hesaplanır
- Tüm frame'lerin piksel değerlerinin ortalaması alınır
- Bu arka plan, statik sahnede değişmeyen bölgeleri temsil eder

### 2. **Foreground Extraction (Ön Plan Çıkarma)**
- Her frame'den arka plan ortalaması çıkarılır
- `cv2.absdiff()` ile mutlak fark hesaplanır
- Threshold uygulanarak binary mask elde edilir
- Hareketli nesne arka plandan ayrılır

### 3. **Morphological Operations (Morfolojik İşlemler)**
- **Erosion (Aşındırma)**: Gürültüyü ve küçük noktaları temizler
- **Dilation (Genişletme)**: Nesne boyutunu geri kazandırır
- Elliptical kernel kullanılır
- Temiz ve düzgün nesne maskesi elde edilir

### 4. **Object Detection (Nesne Tespiti)**
- `cv2.findContours()` ile contour'lar bulunur
- En büyük contour seçilir (nesne olarak kabul edilir)
- `cv2.moments()` ile nesne merkezi hesaplanır
- Geometrik merkez (cx, cy) koordinatları bulunur

### 5. **Visualization (Görselleştirme)**
- Orijinal renkli görüntü üzerinde tespit sonuçları gösterilir
- Yeşil contour ile nesne sınırları çizilir
- Kırmızı nokta ile merkez işaretlenir
- 4'lü grid layout: INPUT, BACKGROUND REMOVED, CLEANED, DETECTED

## 🚀 Kullanım

### Gereksinimler

```bash
pip install opencv-python numpy matplotlib
```

### Programı Çalıştırma

```bash
python3 object_detection.py
```

### Parametreler

`ObjectDetector` sınıfı aşağıdaki parametrelerle özelleştirilebilir:

```python
detector = ObjectDetector('DATA')  # Görüntü klasörü

results = detector.run_detection(
    num_bg_frames=5,      # Arka plan için kullanılacak frame sayısı
    visualize=True,       # Görselleştirme açık/kapalı
    save_results=True,    # Sonuçları kaydet
    save_video=True       # Tracking videosu oluştur
)
```

## 📊 Çıktılar

Program çalıştırıldığında aşağıdaki dosyalar oluşturulur:

1. **`background_average.png`**
   - İlk 5 frame'den hesaplanan arka plan modeli

2. **`detection_results.png`**
   - 4'lü grid görselleştirme
   - INPUT: Orijinal renkli görüntü
   - BACKGROUND REMOVED: Arka plan çıkarılmış görüntü
   - CLEANED: Morfolojik işlemlerle temizlenmiş maske
   - DETECTED: Orijinal görüntü üzerinde tespit sonucu

3. **`tracking_video.mp4`**
   - Tüm frame'lerde nesne takibini gösteren video
   - Her frame'de contour ve merkez gösterilir

4. **`object_trajectory.png`**
   - Nesnenin tüm video boyunca izlediği yol
   - Başlangıç ve bitiş noktaları işaretli

## 🔧 Sınıf ve Fonksiyonlar

### `ObjectDetector` Sınıfı

#### `__init__(data_folder)`
Nesne tespit sistemini başlatır.

#### `load_images(color=False)`
Görüntüleri renkli veya gri tonlamalı olarak yükler.

#### `compute_background_average(images, num_frames=5)`
İlk N frame'den arka plan ortalamasını hesaplar.

#### `extract_foreground(image, background_avg, threshold=30)`
Background subtraction ile ön planı çıkarır.

#### `clean_foreground(foreground_mask, kernel_size=5)`
Erosion ve dilation ile görüntüyü temizler.

#### `detect_object_center(cleaned_mask)`
Contour ve moment kullanarak nesne merkezini bulur.

#### `process_single_image(image, background_avg, original_color, draw_results)`
Tek bir frame'i tüm işlem hattından geçirir.

#### `run_detection(num_bg_frames, visualize, save_results, save_video)`
Tüm sistemi çalıştırır ve tüm frame'lerde takip yapar.

#### `create_tracking_video(tracking_results, output_path, fps=10)`
Tracking sonuçlarından video oluşturur.

#### `plot_trajectory(tracking_results, output_path)`
Nesne hareketinin grafiğini çizer.

#### `visualize_results(results, save_path)`
4'lü grid layout ile sonuçları görselleştirir.

## 📁 Proje Yapısı

```
Assignment 4/
├── DATA/                          # Görüntü dizisi (60 frame)
│   ├── ball00000100.jpg
│   ├── ball00000101.jpg
│   └── ...
├── object_detection.py            # Ana program
├── README.md                      # Bu dosya
├── background_average.png         # Arka plan modeli
├── detection_results.png          # Tespit sonuçları
├── tracking_video.mp4             # Tracking videosu
└── object_trajectory.png          # Hareket yolu grafiği
```

## 🎓 Algoritmik Akış

```
1. Görüntüleri Yükle (Gri + Renkli)
   ↓
2. İlk 5 Frame'den Arka Plan Hesapla
   ↓
3. Her Frame için:
   ├── Background Subtraction
   ├── Binary Thresholding
   ├── Erosion (Gürültü Temizleme)
   ├── Dilation (Nesne Geri Kazanma)
   ├── Contour Detection
   ├── Moment ile Merkez Hesaplama
   └── Orijinal Görüntü Üzerine Çizim
   ↓
4. Sonuçları Kaydet ve Görselleştir
```

## 🔍 Teknik Detaylar

### Background Subtraction
- **Metod**: Frame-to-frame mutlak fark
- **Formül**: `|I(x,y) - B(x,y)|`
- **Threshold**: 30 (piksel değeri)

### Morphological Operations
- **Kernel**: 5x5 Elliptical
- **Erosion**: 2 iterasyon
- **Dilation**: 3 iterasyon

### Moment Hesaplama
- **Merkez X**: `cx = M10 / M00`
- **Merkez Y**: `cy = M01 / M00`

## 📈 Performans

- **İşlenen Frame Sayısı**: 60
- **İşlem Süresi**: ~5-10 saniye (sistem bağımlı)
- **Video FPS**: 10
- **Çıktı Çözünürlüğü**: Orijinal görüntü boyutu

## 🎨 Görselleştirme Renk Kodları

- **Yeşil (0, 255, 0)**: Nesne contour'u
- **Kırmızı (0, 0, 255)**: Nesne merkezi
- **Mavi (255, 0, 0)**: Koordinat metni

## 📝 Notlar

- Program, DATA klasöründeki tüm `.jpg` uzantılı dosyaları işler
- Görüntüler sıralı olarak işlenir (dosya adına göre)
- İlk 5 frame'in statik arka plan içermesi önemlidir
- Threshold ve kernel değerleri sahneye göre ayarlanabilir

## 👨‍💻 Geliştirici

Ömer Faruk Teker  
3. Sınıf - Görüntü İşleme Dersi  
Assignment 4 - Object Detection & Tracking

## 📄 Lisans

Bu proje eğitim amaçlı geliştirilmiştir.
