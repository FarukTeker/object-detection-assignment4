import cv2
import numpy as np
import os
from pathlib import Path
import matplotlib.pyplot as plt

class ObjectDetector:
    def __init__(self, data_folder):
        """
        Nesne Tespit Sınıfını Başlat
        
        Args:
            data_folder: Görüntü dizisini içeren klasör yolu
        """
        self.data_folder = data_folder
        self.image_files = sorted([f for f in os.listdir(data_folder) if f.endswith('.jpg')])
        self.background_avg = None  # Arka plan ortalaması
        
        # İşlem adımları için klasörler oluştur
        self.output_folders = {
            'original': 'output/1_original',
            'background_removed': 'output/2_background_removed',
            'cleaned': 'output/3_cleaned',
            'detected': 'output/4_detected'
        }
        self._create_output_folders()
        
    def _create_output_folders(self):
        """Her işlem adımı için ayrı klasörler oluştur"""
        for folder_path in self.output_folders.values():
            os.makedirs(folder_path, exist_ok=True)
        print("Çıktı klasörleri oluşturuldu:")
        for key, path in self.output_folders.items():
            print(f"  - {path}")
        
    def load_images(self, color=False):
        """Veri klasöründen tüm görüntüleri yükle
        
        Args:
            color: True ise renkli görüntü, False ise gri tonlamalı yükle
            
        Returns:
            Görüntü listesi
        """
        images = []
        for img_file in self.image_files:
            img_path = os.path.join(self.data_folder, img_file)
            if color:
                img = cv2.imread(img_path, cv2.IMREAD_COLOR)  # Renkli yükle
            else:
                img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)  # Gri tonlamalı yükle
            if img is not None:
                images.append(img)
        return images
    
    def compute_background_average(self, images, num_frames=5):
        """
        İlk N görüntüden arka plan ortalamasını hesapla
        
        Args:
            images: Gri tonlamalı görüntü listesi
            num_frames: Arka plan için kullanılacak başlangıç frame sayısı (varsayılan: 5)
            
        Returns:
            Ortalama arka plan görüntüsü
        """
        print(f"İlk {num_frames} frame'den arka plan ortalaması hesaplanıyor...")
        # Arka plan tahmini için sadece ilk N frame'i kullan
        background_frames = images[:num_frames]
        image_stack = np.stack(background_frames, axis=0)
        self.background_avg = np.mean(image_stack, axis=0).astype(np.float32)  # Ortalama hesapla
        print(f"Arka plan frame 0 ile {num_frames-1} arasından hesaplandı")
        return self.background_avg
    
    def extract_foreground(self, image, background_avg, threshold=30):
        """
        Arka plan ortalamasını çıkararak ön planı (foreground) elde et
        
        Args:
            image: Giriş gri tonlamalı görüntü
            background_avg: Arka plan ortalama görüntüsü
            threshold: Ön plan tespiti için eşik değeri
            
        Returns:
            İkili (binary) ön plan maskesi
        """
        # Mevcut görüntüden arka planı çıkar
        diff = cv2.absdiff(image.astype(np.float32), background_avg)
        
        # İkili maske elde etmek için eşikleme uygula to eliminate small details after background subtraction We are keeping obvious foreground cahnges
        _, foreground_mask = cv2.threshold(diff.astype(np.uint8), threshold, 255, cv2.THRESH_BINARY)
        
        return foreground_mask
    
    def clean_foreground(self, foreground_mask, kernel_size=5):
        """
        Morfolojik işlemler (erosion ve dilation) kullanarak ön planı temizle
        
        Args:
            foreground_mask: İkili ön plan maskesi
            kernel_size: Morfolojik kernel boyutu 5x5
            
        Returns:
            Temizlenmiş ikili maske
        """
        # Morfolojik kernel oluştur (elips şeklinde) to track oval objects better
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Gürültüyü kaldırmak için erosion (aşındırma) uygula to remove the small noise
        eroded = cv2.erode(foreground_mask, kernel, iterations=2)
        
        # Nesne boyutunu geri kazandırmak için dilation (genişletme) uygula to restore object size after erosion
        dilated = cv2.dilate(eroded, kernel, iterations=3)
        
        return dilated
    
    def detect_object_center(self, cleaned_mask):
        """
        Contour ve moment kullanarak nesne merkezini tespit et
        
        Args:
            cleaned_mask: Temizlenmiş ikili maske
            
        Returns:
            Merkez koordinatları (cx, cy), contour
        """
        # Contour'ları (konturları) bul
        contours, _ = cv2.findContours(cleaned_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return None, None
        
        # En büyük contour'u al (topun olduğunu varsayıyoruz)
        largest_contour = max(contours, key=cv2.contourArea)
        
        # Merkezi bulmak için moment hesapla to find center calculation of center
        M = cv2.moments(largest_contour)
        
        if M["m00"] != 0:
            cx = int(M["m10"] / M["m00"])  # X koordinatı
            cy = int(M["m01"] / M["m00"])  # Y koordinatı
        else:
            cx, cy = 0, 0
            
        return (cx, cy), largest_contour
    
    def process_single_image(self, image, background_avg, original_color=None, draw_results=False, frame_idx=0, save_steps=False):
        """
        Tek bir görüntüyü tüm işlem hattından geçir
        
        Args:
            image: Giriş gri tonlamalı görüntü
            background_avg: Arka plan ortalaması
            original_color: Orijinal renkli görüntü (varsa)
            draw_results: Tespit sonuçlarını çizilsin mi
            frame_idx: Frame numarası (kaydetme için)
            save_steps: Her adımı ayrı klasöre kaydet
            
        Returns:
            Tüm işlem aşamalarını içeren sözlük
        """
        # Adım 1: Ön planı çıkar
        foreground = self.extract_foreground(image, background_avg)
        
        # Adım 2: Ön planı temizle
        cleaned = self.clean_foreground(foreground)
        
        # Adım 3: Nesne merkezini tespit et
        center, contour = self.detect_object_center(cleaned)
        
        # ORİJİNAL renkli görüntü üzerinde contour'larla sonuç görüntüsü oluştur
        if original_color is not None:
            result_img = original_color.copy()
        else:
            result_img = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
            
        if draw_results and contour is not None:
            # Yeşil renkte contour çiz
            cv2.drawContours(result_img, [contour], -1, (0, 255, 0), 2)
            
            if center is not None:
                # Kırmızı merkez noktası çiz
                cv2.circle(result_img, center, 5, (0, 0, 255), -1)
                # Koordinatları yaz
                cv2.putText(result_img, f"({center[0]},{center[1]})", 
                           (center[0]+10, center[1]-10),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
        
        # Her adımı ayrı klasörlere kaydet (ödev gereksinimi)
        if save_steps:
            filename = f"frame_{frame_idx:04d}.jpg"
            
            # 1. Orijinal
            if original_color is not None:
                cv2.imwrite(os.path.join(self.output_folders['original'], filename), original_color)
            
            # 2. Background Removed
            cv2.imwrite(os.path.join(self.output_folders['background_removed'], filename), foreground)
            
            # 3. Cleaned
            cv2.imwrite(os.path.join(self.output_folders['cleaned'], filename), cleaned)
            
            # 4. Detected
            cv2.imwrite(os.path.join(self.output_folders['detected'], filename), result_img)
        
        return {
            'original': original_color if original_color is not None else image,
            'background_removed': foreground,
            'cleaned': cleaned,
            'detected': result_img,
            'center': center
        }
    
    def visualize_results(self, results, save_path=None):
        """
        Tespit sonuçlarını 2x2 grid düzeninde görselleştir
        
        Args:
            results: İşlem aşamalarını içeren sözlük
            save_path: Görselleştirmeyi kaydetmek için opsiyonel yol
        """
        # 2x2 grid ile 4 farklı aşamayı göster
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))
        fig.suptitle('DETECTION RESULTS', fontsize=16, fontweight='bold')
        
        # SOL ÜST - INPUT: Orijinal renkli görüntü
        original = results['original']
        if len(original.shape) == 3:  # Renkli görüntü ise
            # BGR'den RGB'ye çevir (matplotlib RGB kullanır)
            axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
        else:  # Gri tonlamalı ise
            axes[0, 0].imshow(original, cmap='gray')
        axes[0, 0].set_title('INPUT', fontsize=12, fontweight='bold')
        axes[0, 0].axis('off')  # Eksen çizgilerini kapat
        
        # SAĞ ÜST - BACKGROUND REMOVED: Arka plan çıkarılmış görüntü
        axes[0, 1].imshow(results['background_removed'], cmap='gray')
        axes[0, 1].set_title('BACKGROUND REMOVED', fontsize=12, fontweight='bold')
        axes[0, 1].axis('off')
        
        # SOL ALT - CLEANED: Morfolojik işlemlerle temizlenmiş maske
        axes[1, 0].imshow(results['cleaned'], cmap='gray')
        axes[1, 0].set_title('CLEANED', fontsize=12, fontweight='bold')
        axes[1, 0].axis('off')
        
        # SAĞ ALT - DETECTED: Orijinal renkli görüntü üzerinde tespit sonucu
        # Yeşil contour ve kırmızı merkez noktası ile
        axes[1, 1].imshow(cv2.cvtColor(results['detected'], cv2.COLOR_BGR2RGB))
        axes[1, 1].set_title('DETECTED', fontsize=12, fontweight='bold')
        axes[1, 1].axis('off')
        
        plt.tight_layout()  # Otomatik boşluk ayarla
        
        # Belirtilen yola kaydet
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Sonuçlar kaydedildi: {save_path}")
        
        # Ek olarak display versiyonunu da kaydet
        plt.savefig('detection_results_display.png', dpi=150, bbox_inches='tight')
        plt.close()  # Belleği temizle
    
    def run_detection(self, num_bg_frames=5, visualize=True, save_results=True, save_video=True):
        """
        Tam tespit hattını çalıştır - tüm frame'lerde nesneyi takip et
        
        Args:
            num_bg_frames: Arka plan için kullanılacak başlangıç frame sayısı (varsayılan: 5)
            visualize: Görselleştirme yapılsın mı
            save_results: Sonuçlar kaydedilsin mi
            save_video: Takip videosu oluşturulsun mu
        """
        print("Görüntüler yükleniyor...")
        # Hem gri hem renkli versiyonları yükle
        images_gray = self.load_images(color=False)  # İşlemler için gri
        images_color = self.load_images(color=True)  # Görselleştirme için renkli
        print(f"{len(images_gray)} görüntü yüklendi")
        
        # İlk N frame'den arka plan ortalamasını hesapla (gri tonlamalı)
        self.compute_background_average(images_gray, num_frames=num_bg_frames)
        
        # Arka planı görselleştirme için kaydet
        cv2.imwrite('background_average.png', self.background_avg.astype(np.uint8))
        print(f"Arka plan kaydedildi: background_average.png")
        
        # Tüm frame'lerde nesneyi takip et
        print(f"\nTüm {len(images_gray)} frame'de nesne takip ediliyor...")
        print("Her frame için işlem adımları ayrı klasörlere kaydediliyor...")
        
        tracking_results = []  # Her frame'in sonuçlarını sakla
        
        # Her frame'i işle
        for idx, (img_gray, img_color) in enumerate(zip(images_gray, images_color)):
            # Gri görüntüde işlem yap, sonucu renkli görüntü üzerinde göster
            # save_steps=True ile her adımı kaydet
            results = self.process_single_image(img_gray, self.background_avg, 
                                                original_color=img_color, 
                                                draw_results=True,
                                                frame_idx=idx,
                                                save_steps=True)
            tracking_results.append(results)
            
            # İlerlemeyi göster (her 10 frame'de bir) to show progress every 10 frames
            if idx % 10 == 0:
                print(f"İşlenen frame: {idx}/{len(images_gray)} - Adımlar kaydedildi")
        
        print(f"\nTüm {len(images_gray)} frame için takip tamamlandı")
        print(f"Her frame'in işlem adımları ayrı klasörlerde saklandı:")
        for key, folder in self.output_folders.items():
            print(f"  - {folder}/")
        
        # Örnek frame görselleştirmesi (dizinin ortasından) to show sample visualization from middle frame
        sample_idx = len(images_gray) // 2
        sample_results = tracking_results[sample_idx]
        
        print(f"\nFrame {sample_idx} için örnek görselleştirme:")
        if sample_results['center']:
            print(f"Nesne merkezi tespit edildi: {sample_results['center']}")
        else:
            print("Nesne tespit edilemedi")
        
        # Sonuçları görselleştir to show visualization
        if visualize:
            save_path = 'detection_results.png' if save_results else None
            self.visualize_results(sample_results, save_path)
        
        # Takip videosu oluştur to create tracking video
        if save_video and len(tracking_results) > 0:
            self.create_tracking_video(tracking_results, 'tracking_video.mp4')
            # 4-panel birleşik video oluştur (Original, Background Removed, Cleaned, Detected)
            self.create_combined_video(tracking_results, 'combined_process_video.mp4')
        
        # Hareket yolu grafiğini oluştur
        if save_results:
            self.plot_trajectory(tracking_results, 'object_trajectory.png')
        
        return tracking_results
    
    def create_tracking_video(self, tracking_results, output_path, fps=10):
        """
        Tüm frame'lerdeki nesne takibini gösteren video oluştur
        
        Args:
            tracking_results: Her frame için sonuç sözlüklerinin listesi
            output_path: Çıktı videosunun kaydedileceği yol
            fps: Çıktı videosu için saniyedeki frame sayısı
        """
        print(f"\nTakip videosu oluşturuluyor...")
        
        if len(tracking_results) == 0:
            print("Video oluşturmak için sonuç yok")
            return
        
        # Frame boyutlarını al (ilk frame'den)
        height, width = tracking_results[0]['detected'].shape[:2]
        
        # Video yazıcı oluştur (mp4v codec kullan)
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        # Her frame'i videoya ekle
        for result in tracking_results:
            out.write(result['detected'])  # Tespit sonuçlu frame'i yaz
        
        out.release()  # Video dosyasını kapat
        print(f"Takip videosu kaydedildi: {output_path}")
    
    def create_combined_video(self, tracking_results, output_path, fps=10):
        """
        4 işlem adımını (Original, Background Removed, Cleaned, Detected) 
        2x2 grid'de gösteren birleşik video oluştur
        
        Args:
            tracking_results: Her frame için sonuç sözlüklerinin listesi
            output_path: Çıktı videosunun kaydedileceği yol
            fps: Çıktı videosu için saniyedeki frame sayısı
        """
        print(f"\nBirleşik 4-panel video oluşturuluyor...")
        
        if len(tracking_results) == 0:
            print("Video oluşturmak için sonuç yok")
            return
        
        # İlk frame'den boyutları al
        first_result = tracking_results[0]
        h, w = first_result['detected'].shape[:2]
        
        # 2x2 grid için toplam boyut (her panel yarı boyutta)
        grid_width = w * 2
        grid_height = h * 2
        
        # Video yazıcı oluştur
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(output_path, fourcc, fps, (grid_width, grid_height))
        
        # Her frame için 2x2 grid oluştur
        for idx, result in enumerate(tracking_results):
            # 1. Original (renkli)
            original = result['original']
            if len(original.shape) == 2:  # Gri ise renkli yap
                original = cv2.cvtColor(original, cv2.COLOR_GRAY2BGR)
            
            # 2. Background Removed (gri -> renkli)
            bg_removed = cv2.cvtColor(result['background_removed'], cv2.COLOR_GRAY2BGR)
            
            # 3. Cleaned (gri -> renkli)
            cleaned = cv2.cvtColor(result['cleaned'], cv2.COLOR_GRAY2BGR)
            
            # 4. Detected (zaten renkli)
            detected = result['detected']
            
            # Başlık ekle
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.7
            font_thickness = 2
            color = (255, 255, 255)
            bg_color = (0, 0, 0)
            
            def add_title(img, text):
                img = img.copy()
                # Siyah arka plan kutusu
                cv2.rectangle(img, (0, 0), (w, 40), bg_color, -1)
                # Beyaz metin
                cv2.putText(img, text, (10, 28), font, font_scale, color, font_thickness)
                return img
            
            original = add_title(original, "INPUT")
            bg_removed = add_title(bg_removed, "BACKGROUND REMOVED")
            cleaned = add_title(cleaned, "CLEANED")
            detected = add_title(detected, "DETECTED")
            
            # Frame numarasını detected'a ekle
            frame_text = f"Frame: {idx+1}/{len(tracking_results)}"
            cv2.putText(detected, frame_text, (10, h-10), font, 0.5, (255, 255, 0), 1)
            
            # Üst satır: Original | Background Removed
            top_row = np.hstack([original, bg_removed])
            
            # Alt satır: Cleaned | Detected
            bottom_row = np.hstack([cleaned, detected])
            
            # 2x2 grid birleştir
            grid = np.vstack([top_row, bottom_row])
            
            # Videoya yaz
            out.write(grid)
        
        out.release()
        print(f"Birleşik 4-panel video kaydedildi: {output_path}")
    
    def plot_trajectory(self, tracking_results, output_path):
        """
        Tespit edilen nesnenin hareket yolunu çiz
        
        Args:
            tracking_results: Her frame için sonuç sözlüklerinin listesi
            output_path: Yol grafiğinin kaydedileceği yol
        """
        print(f"\nNesne yolu çiziliyor...")
        
        # Merkez noktalarını çıkar (None olmayanlar)
        centers = [r['center'] for r in tracking_results if r['center'] is not None]
        
        if len(centers) == 0:
            print("Çizilecek nesne merkezi yok")
            return
        
        # X ve Y koordinatlarını ayır
        x_coords = [c[0] for c in centers]
        y_coords = [c[1] for c in centers]
        frame_numbers = list(range(len(centers)))  # Frame numaraları
        
        # 2 ayrı grafik oluştur: X-Y düzlemi ve Zaman-Pozisyon grafikleri
        fig = plt.figure(figsize=(16, 6))
        
        # SOL PANEL: X-Y düzleminde hareket yolu (2D görünüm)
        ax1 = plt.subplot(1, 2, 1)
        ax1.plot(x_coords, y_coords, 'b-o', markersize=3, linewidth=1, label='Hareket Yolu')
        ax1.scatter(x_coords[0], y_coords[0], c='green', s=150, marker='o', 
                   label='Başlangıç', zorder=5, edgecolors='black', linewidths=2)
        ax1.scatter(x_coords[-1], y_coords[-1], c='red', s=150, marker='x', 
                   label='Bitiş', zorder=5, linewidths=3)
        ax1.set_xlabel('X Pozisyonu (piksel)', fontsize=12)
        ax1.set_ylabel('Y Pozisyonu (piksel)', fontsize=12)
        ax1.set_title('Nesne Hareket Yolu (X-Y Düzlemi)', fontsize=14, fontweight='bold')
        ax1.legend(loc='best')
        ax1.grid(True, alpha=0.3)
        ax1.invert_yaxis()  # Y eksenini ters çevir
        ax1.set_aspect('equal', adjustable='box')  # Eşit ölçek
        
        # SAĞ PANEL: Zaman-Pozisyon grafikleri (X ve Y ayrı ayrı)
        ax2 = plt.subplot(1, 2, 2)
        ax2.plot(frame_numbers, x_coords, 'b-o', markersize=4, linewidth=2, 
                label='X Pozisyonu', alpha=0.7)
        ax2.plot(frame_numbers, y_coords, 'r-s', markersize=4, linewidth=2, 
                label='Y Pozisyonu', alpha=0.7)
        ax2.scatter(frame_numbers[0], x_coords[0], c='green', s=150, marker='o', 
                   zorder=5, edgecolors='black', linewidths=2)
        ax2.scatter(frame_numbers[0], y_coords[0], c='green', s=150, marker='o', 
                   zorder=5, edgecolors='black', linewidths=2)
        ax2.set_xlabel('Frame Numarası', fontsize=12)
        ax2.set_ylabel('Pozisyon (piksel)', fontsize=12)
        ax2.set_title('Zaman-Pozisyon Grafiği', fontsize=14, fontweight='bold')
        ax2.legend(loc='best')
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"Hareket yolu grafiği kaydedildi: {output_path}")
        plt.close()  # Belleği temizle


def main():
    """Ana fonksiyon - nesne tespitini çalıştır"""
    # Veri klasörü yolunu belirle
    data_folder = 'DATA'
    
    # Tespit edici sınıfını oluştur
    detector = ObjectDetector(data_folder)
    
    # Tüm frame'lerde takip ile tespiti çalıştır
    print("="*50)
    print("NESNE TESPİT VE TAKİP SİSTEMİ")
    print("="*50)
    
    results = detector.run_detection(
        num_bg_frames=5,      # Arka plan için ilk 5 frame'i kullan
        visualize=True,       # Görselleştirme yap
        save_results=True,    # Sonuçları kaydet
        save_video=True       # Takip videosu oluştur
    )
    
    print("\n" + "="*50)
    print("İşlem tamamlandı!")
    print(f"Toplam işlenen frame sayısı: {len(results)}")
    print("="*50)


if __name__ == "__main__":
    # Program doğrudan çalıştırıldığında ana fonksiyonu başlat
    main()
