#include "DrawingUI.h"

#include "AppConfig.h"
#include "CNN.h"
#include "DatasetLoader.h"
#include "FeatureMapExporter.h"
#include "Preprocessing.h"
#include "Trainer.h"
#include "TrainingHistory.h"

#import <Cocoa/Cocoa.h>
#include <mach-o/dyld.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <memory>
#include <sstream>
#include <thread>
#include <string>

using namespace std;

namespace handwriting {
namespace {

constexpr int kCanvasPixels = 280;

string project_file(const filesystem::path& relative) {
    char executableBuffer[4096]{};
    uint32_t executableSize = sizeof(executableBuffer);
    filesystem::path executableStart;
    if (_NSGetExecutablePath(executableBuffer, &executableSize) == 0) {
        executableStart = filesystem::weakly_canonical(executableBuffer).parent_path();
    }
    filesystem::path starts[2] = {
        filesystem::current_path(),
        executableStart
    };
    for (int start_index = 0; start_index < 2; start_index++) {
        const filesystem::path& start = starts[start_index];
        filesystem::path current = start;
        for (int i = 0; i < 8; i++) {
            const filesystem::path candidate = current / relative;
            if (filesystem::exists(candidate)) {
                return candidate.lexically_normal().string();
            }
            if (filesystem::exists(current / "CMakeLists.txt") &&
                filesystem::exists(current / "config")) {
                return candidate.lexically_normal().string();
            }
            if (!current.has_parent_path()) {
                break;
            }
            current = current.parent_path();
        }
    }
    return (starts[1] / relative).lexically_normal().string();
}

Dataset* load_sources(const DatasetSource* sources, int count, int classes) {
    if (!sources || count <= 0) {
        return nullptr;
    }
    Dataset* combined = new Dataset(28, 28, classes);
    try {
        for (int i = 0; i < count; i++) {
            Dataset* part = load_idx_dataset(sources[i], classes);
            combined->append(*part);
            delete part;
        }
    } catch (...) {
        delete combined;
        throw;
    }
    return combined;
}

NSString* ns_string(const string& value) {
    return [NSString stringWithUTF8String:value.c_str()];
}

// Veriyi yukle ve %80/%10/%10 bol. Pointer'larin sahibi cagirandir.
void prepare_data(const AppConfig& config, Dataset*& all, Dataset*& training,
                  Dataset*& validation, Dataset*& test) {
    all = load_sources(config.training_sources, config.training_source_count,
                       config.architecture.output_classes);
    split_dataset_three_way(*all, config.validation_ratio, config.test_ratio,
                            config.training.shuffle_seed, training, validation, test);
    delete all;
    all = nullptr;
}

string describe_split(const AppConfig& config, const Dataset& training,
                      const Dataset& validation, const Dataset& test) {
    ostringstream split;
    split << "Train=" << training.size() << " | Validation=" << validation.size()
          << " | Test=" << test.size() << " | Eğitim: bağımsız CNN+FCN | Validation CPU thread="
          << (config.training.cpu_threads == 0
                  ? static_cast<int>(thread::hardware_concurrency())
                  : config.training.cpu_threads);
    return split.str();
}

// Test report: statistics on the complete test set and five examples per class.
NSDictionary* make_test_report(CNN& model, const string* names, const Dataset& test) {
    const int classes = model.architecture().output_classes;
    if (test.empty() || !names || test.classes() != classes ||
        test.rows() != model.architecture().input_height ||
        test.cols() != model.architecture().input_width || model.architecture().input_channels != 1) {
        throw runtime_error("Test verisi bos veya model ile uyumsuz");
    }
    unique_ptr<Metrics> metrics(Trainer::evaluate(model, test));
    NSMutableArray<NSString*>* labels = [NSMutableArray array];
    NSMutableArray<NSNumber*>* errors = [NSMutableArray array];
    NSMutableArray<NSString*>* details = [NSMutableArray array];
    NSMutableArray<NSString*>* rows = [NSMutableArray array];
    // Fixed character widths; the view uses a monospaced font.
    const auto formatRow = [](const string& label, const string& testCount,
                              const string& correctCount, const string& wrongCount,
                              const string& accuracy, const string& error) {
        ostringstream out;
        out << left << setw(6) << label << " | "
            << right << setw(7) << testCount << " | "
            << setw(7) << correctCount << " | " << setw(7) << wrongCount << " | "
            << setw(10) << accuracy << " | " << setw(7) << error;
        return out.str();
    };
    const string header = formatRow("Sinif", "Test", "Dogru", "Yanlis", "Dogruluk %", "Hata %");
    const string separator(header.size(), '-');
    ostringstream overview;
    overview << header << '\n' << separator << '\n';
    uint64_t total = 0, correct = 0;
    for (int c = 0; c < classes; ++c) {
        uint64_t n = 0;
        for (int p = 0; p < classes; ++p) n += metrics->confusion_matrix[size_t(c)*classes+p];
        const uint64_t ok = metrics->confusion_matrix[size_t(c)*classes+c];
        total += n; correct += ok;
        const double err = n ? 100.0 * (n-ok)/n : -1.0;
        [labels addObject:ns_string(names[c])];
        [errors addObject:@(err)];
        ostringstream accuracyText, errorText;
        if (n) {
            accuracyText << fixed << setprecision(2) << (100.0-err);
            errorText << fixed << setprecision(2) << err;
        } else {
            accuracyText << "N/A"; errorText << "N/A";
        }
        const string row = formatRow(names[c], to_string(n), to_string(ok), to_string(n-ok),
                                     accuracyText.str(), errorText.str());
        overview << row << '\n';
        [rows addObject:ns_string(row)];
        ostringstream detail;
        detail << header << '\n' << separator << '\n'
               << row << "\n\nYanlis tahminler (gercek -> tahmin: adet)\n";
        if (n == ok) detail << (n ? "Yanlis tahmin yok.\n" : "Test ornegi yok.\n");
        for (int p = 0; p < classes; ++p) {
            const uint64_t count = metrics->confusion_matrix[size_t(c)*classes+p];
            if (p != c && count) detail << names[c] << " -> " << names[p] << ": " << count << '\n';
        }
        detail << "\nTest sirasindaki ilk 5 ornek (sinif istatistigi tum orneklerden):\n";
        detail << fixed;
        int shown = 0;
        for (size_t i = 0; i < test.size() && shown < 5; ++i) {
            if (test.label(i) != c) continue;
            const float* scores = model.forward(test.image(i));
            const int p = model.predicted_class();
            detail << "\nOrnek #" << (i+1) << " | Gercek: " << names[c] << " | Tahmin: "
                   << names[p] << (p == c ? " | DOGRU" : " | YANLIS")
                   << " | Loss: " << setprecision(6) << model.loss_for_target(c) << '\n';
            for (int k = 0; k < classes; ++k)
                detail << names[k] << ':' << setprecision(4) << scores[k]
                       << ((k+1)%6 == 0 ? "\n" : "  ");
            detail << '\n';
            ++shown;
        }
        [details addObject:ns_string(detail.str())];
    }
    ostringstream summary;
    summary << fixed << setprecision(2) << "Test: " << total << " | Dogru: " << correct
            << " | Yanlis: " << (total-correct) << " | Dogruluk: " << metrics->accuracy
            << "% | Hata: " << (100.0-metrics->accuracy) << "%\n"
            << "Ortalama test loss (yarim kare hata): " << setprecision(6) << metrics->loss;
    summary << "\nAg: " << (classes == 10 ? "Rakam CNN+FCN (10 cikis)"
                              : classes == 26 ? "Harf CNN+FCN (26 cikis)" : "CNN+FCN")
            << ". Degerlendirme: bu agin tum cikislari arasinda argmax.";
    overview << "\nSigmoid skorlari bagimsizdir, toplamlari 1 olmak zorunda degildir.\n";
    NSMutableArray<NSDictionary*>* groups = [NSMutableArray array];
    const auto addGroup = [&](NSString* title, NSUInteger start, NSUInteger length,
                              uint64_t groupTotal, uint64_t groupCorrect) {
        const NSRange range = NSMakeRange(start, length);
        NSMutableString* table = [NSMutableString stringWithFormat:@"%@\n\n%@\n%@\n",
            title, ns_string(header), ns_string(separator)];
        for (NSString* row in [rows subarrayWithRange:range]) {
            [table appendFormat:@"%@\n", row];
        }
        ostringstream acc, err;
        if (groupTotal) {
            acc << fixed << setprecision(2) << 100.0 * groupCorrect / groupTotal;
            err << fixed << setprecision(2) << 100.0 * (groupTotal-groupCorrect) / groupTotal;
        } else {
            acc << "N/A"; err << "N/A";
        }
        [table appendFormat:@"%@\n%@\n\n", ns_string(separator),
            ns_string(formatRow("Toplam", to_string(groupTotal), to_string(groupCorrect),
                                to_string(groupTotal-groupCorrect), acc.str(), err.str()))];
        [table appendString:@"Yanlış tahmin ayrıntıları ve örnek sigmoid skorları\nRaporu Kaydet… ile dışa aktarılabilir.\n"];
        [groups addObject:@{@"title":title, @"labels":[labels subarrayWithRange:range],
                            @"errors":[errors subarrayWithRange:range], @"table":table}];
    };
    addGroup(classes == 10 ? @"Rakamlar" : (classes == 26 ? @"Harfler" : @"Sınıflar"),
             0, static_cast<NSUInteger>(classes), total, correct);
    return @{@"summary":ns_string(summary.str()), @"labels":labels, @"errors":errors,
             @"overall":ns_string(overview.str()), @"details":details, @"groups":groups};
}

NSDictionary* save_and_test(const AppConfig& config, CNN& model, const string* names,
                            const EpochReport* reports, int report_count, const Dataset& test) {
    model.save(config.model_path, names, config.architecture.output_classes,
        "28x28 grayscale [0,1]; CPU bagimsiz CNN+FCN; EMNIST transpose v2; mouse crop/aspect/center-of-mass");
    save_training_history(config.history_path, reports, report_count);
    return make_test_report(model, names, test);
}

// [begin, end) araligindaki en yuksek 3 skorun indekslerini bul; bos yerler -1 kalir.
void find_top_three(const float* probabilities, int begin, int end, int* top) {
    const int range = end - begin;
    for (int slot = 0; slot < 3 && slot < range; slot++) {
        for (int i = begin; i < end; i++) {
            bool already_used = false;
            for (int s = 0; s < slot; s++) {
                if (top[s] == i) {
                    already_used = true;
                    break;
                }
            }
            if (already_used) {
                continue;
            }
            if (top[slot] == -1 || probabilities[i] > probabilities[top[slot]]) {
                top[slot] = i;
            }
        }
    }
}

// Secili basliktaki TUM sigmoid skorlarini normalize edip ilk 3'u metne cevir.
// Softmax degildir: exp kullanilmaz, egitim ciktilari degismez.
NSString* format_predictions(const float* probabilities, int begin, int end,
                             const int* top, const string* class_names, bool letters) {
    double total = 0.0;
    for (int i = begin; i < end; i++) {
        total += probabilities[i];
    }

    NSMutableString* result = [NSMutableString string];
    for (int slot = 0; slot < 3 && top[slot] >= 0; slot++) {
        string name = class_names[top[slot]];
        if (letters && name.size() == 1) {
            name += '/';
            name += static_cast<char>(tolower(name[0]));
        }
        if (total > 0.0 && isfinite(total)) {
            const double percentage = 100.0 * probabilities[top[slot]] / total;
            [result appendFormat:@"%d. %s (%.2f%%)\n", slot + 1, name.c_str(), percentage];
        } else {
            [result appendFormat:@"%d. %s (normalize edilemedi)\n", slot + 1, name.c_str()];
        }
    }
    // Son \n'i kaldır
    if (result.length > 0) {
        [result deleteCharactersInRange:NSMakeRange(result.length - 1, 1)];
    }
    return result;
}

}  // namespace
}  // namespace handwriting

using handwriting::kCanvasPixels;

@class MacController;

@interface TestErrorGraphView : NSView
@property(nonatomic, copy) NSArray<NSString*>* labels;
@property(nonatomic, copy) NSArray<NSNumber*>* errors;
@end
@implementation TestErrorGraphView
- (BOOL)isFlipped { return YES; }
- (void)drawRect:(NSRect)dirtyRect {
    [NSColor.windowBackgroundColor setFill];
    NSRectFill(dirtyRect);
    NSDictionary* style = @{NSFontAttributeName:[NSFont systemFontOfSize:12],
                            NSForegroundColorAttributeName:NSColor.labelColor};
    [@"Sınıf    Doğru (yeşil) / Yanlış (kırmızı)    Hata" drawAtPoint:NSMakePoint(8,5) withAttributes:style];
    const CGFloat width = std::max<CGFloat>(100, self.bounds.size.width-120);
    for (NSUInteger i=0; i<self.labels.count; ++i) {
        const CGFloat y = 30+23*i;
        [self.labels[i] drawAtPoint:NSMakePoint(10,y) withAttributes:style];
        const double e = self.errors[i].doubleValue;
        if (e<0) {
            [@"Test örneği yok" drawAtPoint:NSMakePoint(48,y) withAttributes:style];
            continue;
        }
        const CGFloat wrong = width * std::min(100.0,std::max(0.0,e))/100.0;
        [NSColor.systemGreenColor setFill];
        NSRectFill(NSMakeRect(48,y+2,width-wrong,13));
        [NSColor.systemRedColor setFill];
        NSRectFill(NSMakeRect(48+width-wrong,y+2,wrong,13));
        [[NSString stringWithFormat:@"%.1f%%",e] drawAtPoint:NSMakePoint(55+width,y) withAttributes:style];
    }
}
@end

@interface LossGraphView : NSView
@property(nonatomic, strong) NSMutableArray<NSNumber*>* trainingLosses;
@property(nonatomic, strong) NSMutableArray<NSNumber*>* validationLosses;
- (void)resetGraph;
- (void)addTrainingLoss:(float)trainingLoss validationLoss:(float)validationLoss;
@end

@implementation LossGraphView
- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        _trainingLosses = [NSMutableArray array];
        _validationLosses = [NSMutableArray array];
        self.wantsLayer = YES;
        self.layer.backgroundColor = NSColor.whiteColor.CGColor;
        self.layer.borderColor = NSColor.lightGrayColor.CGColor;
        self.layer.borderWidth = 1.0;
    }
    return self;
}
- (void)resetGraph {
    [self.trainingLosses removeAllObjects];
    [self.validationLosses removeAllObjects];
    [self setNeedsDisplayInRect:self.bounds];
}
- (void)addTrainingLoss:(float)trainingLoss validationLoss:(float)validationLoss {
    [self.trainingLosses addObject:@(trainingLoss)];
    [self.validationLosses addObject:@(validationLoss)];
    [self setNeedsDisplayInRect:self.bounds];
    [self displayIfNeeded];
}
- (void)drawRect:(NSRect)dirtyRect {
    [super drawRect:dirtyRect];
    const NSRect bounds = self.bounds;

    [[NSColor colorWithWhite:0.97 alpha:1.0] setFill];
    NSRectFill(bounds);

    NSDictionary* titleAttr = @{
        NSFontAttributeName: [NSFont boldSystemFontOfSize:13],
        NSForegroundColorAttributeName: NSColor.blackColor
    };
    NSDictionary* axisTitleAttr = @{
        NSFontAttributeName: [NSFont boldSystemFontOfSize:11],
        NSForegroundColorAttributeName: [NSColor colorWithWhite:0.25 alpha:1.0]
    };
    NSDictionary* axisAttr = @{
        NSFontAttributeName: [NSFont systemFontOfSize:10],
        NSForegroundColorAttributeName: NSColor.darkGrayColor
    };

    [@"Eğitim / Validation Loss Grafiği" drawAtPoint:NSMakePoint(16, bounds.size.height - 24)
                                     withAttributes:titleAttr];

    const NSUInteger count = self.trainingLosses.count;
    if (count == 0) {
        NSDictionary* emptyAttr = @{
            NSFontAttributeName: [NSFont systemFontOfSize:12],
            NSForegroundColorAttributeName: NSColor.darkGrayColor
        };
        [@"İlk epoch tamamlandığında grafik burada oluşacak."
            drawAtPoint:NSMakePoint(25, bounds.size.height / 2)
          withAttributes:emptyAttr];
        return;
    }

    const CGFloat left = 58, right = bounds.size.width - 20;
    const CGFloat bottom = 42, top = bounds.size.height - 44;

    // Y ekseni üst sınırı
    float yMax = 0.01F;
    for (NSUInteger i = 0; i < self.trainingLosses.count; i++) {
        yMax = max(yMax, self.trainingLosses[i].floatValue);
        yMax = max(yMax, self.validationLosses[i].floatValue);
    }
    yMax *= 1.15F;

    // Sağ üstte gösterge (Legend)
    NSColor* barColor  = [NSColor colorWithRed:0.18 green:0.38 blue:0.85 alpha:0.88];
    NSColor* barBorder = [NSColor colorWithRed:0.06 green:0.18 blue:0.65 alpha:1.0];
    NSColor* validationColor = [NSColor colorWithRed:0.95 green:0.55 blue:0.12 alpha:0.92];
    [barColor setFill];
    NSRectFill(NSMakeRect(right - 340, bounds.size.height - 23, 12, 12));
    [@"Mavi: Eğitim Loss" drawAtPoint:NSMakePoint(right - 322, bounds.size.height - 25)
                      withAttributes:axisTitleAttr];
    [validationColor setFill];
    NSRectFill(NSMakeRect(right - 170, bounds.size.height - 23, 12, 12));
    [@"Turuncu: Validation Loss" drawAtPoint:NSMakePoint(right - 152, bounds.size.height - 25)
                             withAttributes:axisTitleAttr];

    // Yatay ızgara + Y etiketleri
    constexpr int kGridLines = 5;
    for (int g = 0; g <= kGridLines; g++) {
        const float ratio = static_cast<float>(g) / kGridLines;
        const CGFloat y = bottom + (top - bottom) * ratio;
        [[NSColor colorWithWhite:0.84 alpha:1.0] setStroke];
        NSBezierPath* grid = [NSBezierPath bezierPath];
        [grid moveToPoint:NSMakePoint(left, y)];
        [grid lineToPoint:NSMakePoint(right, y)];
        const CGFloat dash[2] = {4.0, 3.0};
        [grid setLineDash:dash count:2 phase:0];
        [grid stroke];
        NSString* label = [NSString stringWithFormat:@"%.3f", yMax * ratio];
        [label drawAtPoint:NSMakePoint(6, y - 6) withAttributes:axisAttr];
    }

    // Eksen çerçevesi
    [NSColor.darkGrayColor setStroke];
    NSBezierPath* axes = [NSBezierPath bezierPath];
    [axes moveToPoint:NSMakePoint(left, top)];
    [axes lineToPoint:NSMakePoint(left, bottom)];
    [axes lineToPoint:NSMakePoint(right, bottom)];
    axes.lineWidth = 1.5;
    [axes stroke];

    // Eksen anlamları / başlıkları
    [@"▲ Loss (Kayıp Değeri)" drawAtPoint:NSMakePoint(left - 24, top + 6)
                             withAttributes:axisTitleAttr];
    [@"Sütunlar: Epoch (Eğitim Turu) ▶" drawAtPoint:NSMakePoint((left + right) / 2.0 - 85, 4)
                                      withAttributes:axisTitleAttr];

    const CGFloat totalWidth = right - left;
    const CGFloat groupWidth = totalWidth / static_cast<CGFloat>(count);
    const CGFloat barMargin  = groupWidth * 0.12;
    const CGFloat barWidth   = groupWidth - barMargin * 2.0;

    // Her epoch icin yan yana iki sutun: egitim (mavi), validation (turuncu).
    const CGFloat halfWidth = barWidth / 2.0;
    for (NSUInteger i = 0; i < count; i++) {
        const CGFloat barX = left + groupWidth * i + barMargin;
        const float losses[2] = {self.trainingLosses[i].floatValue,
                                 self.validationLosses[i].floatValue};
        for (int series = 0; series < 2; series++) {
            const CGFloat barH = (top - bottom) * clamp(losses[series] / yMax, 0.0F, 1.0F);
            const NSRect barRect = NSMakeRect(barX + halfWidth * series, bottom,
                                              halfWidth, max(barH, 1.0));
            NSBezierPath* bar = [NSBezierPath bezierPathWithRoundedRect:barRect
                                                               xRadius:2 yRadius:2];
            [(series == 0 ? barColor : validationColor) setFill];
            [bar fill];
            [barBorder setStroke];
            bar.lineWidth = 0.6;
            [bar stroke];
        }

        // X ekseni epoch numarası
        const int epochNum = static_cast<int>(i) + 1;
        if (count <= 20 || epochNum % 5 == 0 || epochNum == 1) {
            NSString* ep = [NSString stringWithFormat:@"%d", epochNum];
            [ep drawAtPoint:NSMakePoint(barX + barWidth / 2.0 - 6, bottom - 18)
             withAttributes:axisAttr];
        }
    }
}
@end

@interface DrawingCanvasView : NSView {
@public
    uint8_t pixels[kCanvasPixels * kCanvasPixels];
}
- (void)clearCanvas;
@end

@implementation DrawingCanvasView
- (instancetype)initWithFrame:(NSRect)frame {
    self = [super initWithFrame:frame];
    if (self) {
        memset(pixels, 0, sizeof(pixels));
        self.wantsLayer = YES;
        self.layer.borderColor = NSColor.grayColor.CGColor;
        self.layer.borderWidth = 1.0;
    }
    return self;
}
- (BOOL)acceptsFirstResponder { return YES; }
- (void)clearCanvas {
    memset(pixels, 0, sizeof(pixels));
    [self setNeedsDisplay:YES];
}
- (void)paintAt:(NSPoint)point {
    const CGFloat scaleX = kCanvasPixels / self.bounds.size.width;
    const CGFloat scaleY = kCanvasPixels / self.bounds.size.height;
    const int cx = point.x * scaleX;
    // macOS NSView: y=0 altta; piksel dizimizde y=0 üstte (MNIST gibi).
    // Dikey ekseni tersine çeviriyoruz.
    const int cy = kCanvasPixels - 1 - static_cast<int>(point.y * scaleY);
    constexpr int radius = 9;
    for (int dy = -radius; dy <= radius; dy++) {
        for (int dx = -radius; dx <= radius; dx++) {
            const float distance = sqrt(static_cast<float>(dx * dx + dy * dy));
            if (distance > radius) {
                continue;
            }
            const int x = cx + dx, y = cy + dy;
            if (x < 0 || x >= kCanvasPixels || y < 0 || y >= kCanvasPixels) {
                continue;
            }
            const int value = 100 + 155 * (1.0F - distance / (radius + 1.0F));
            uint8_t& pixel = pixels[y * kCanvasPixels + x];
            pixel = static_cast<uint8_t>(max<int>(pixel, value));
        }
    }
    [self setNeedsDisplay:YES];
}
- (void)mouseDown:(NSEvent*)event {
    [self paintAt:[self convertPoint:event.locationInWindow fromView:nil]];
}
- (void)mouseDragged:(NSEvent*)event {
    [self paintAt:[self convertPoint:event.locationInWindow fromView:nil]];
}
- (void)drawRect:(NSRect)dirtyRect {
    [NSColor.blackColor setFill];
    NSRectFill(self.bounds);
    const CGFloat sx = self.bounds.size.width / kCanvasPixels;
    const CGFloat sy = self.bounds.size.height / kCanvasPixels;
    for (int y = 0; y < kCanvasPixels; y++) {
        for (int x = 0; x < kCanvasPixels; x++) {
            const uint8_t value = pixels[y * kCanvasPixels + x];
            if (value == 0) {
                continue;
            }
            [[NSColor colorWithWhite:value / 255.0 alpha:1.0] setFill];
            // piksel y=0 üstte; ekranda (kCanvasPixels-1-y)*sy == altta ters render.
            const CGFloat screen_y = (kCanvasPixels - 1 - y) * sy;
            NSRectFill(NSMakeRect(x * sx, screen_y, max<CGFloat>(sx, 1.0),
                                  max<CGFloat>(sy, 1.0)));
        }
    }
}
@end

// ---- Feature Map penceresi: 3x3 grid (CONV / RELU / POOL satirlari, katman sutunlari) ----
// Her panel bir katmanin TUM feature map'lerini kare, esit boyutlu ve ortalanmis karolar
// olarak cizer. Gosterim normalizasyonu (modelin float ciktisi degismez):
//  - ReLU / POOL: deger / harita maksimumu, [0,1] araligina kirpilir (negatif yok -> 0 siyah).
//  - CONV (ReLU oncesi): min-max; negatifler koyu gri, 0 orta gri, pozitifler acik gri olur.
//    Boylece ReLU'nun negatifleri 0'a cektigi CONV ile RELU arasindaki farktan gorulur.
static NSImage* FeatureMapGrayImage(const float* map, int width, int height, bool min_max) {
    NSBitmapImageRep* rep = [[NSBitmapImageRep alloc]
        initWithBitmapDataPlanes:NULL pixelsWide:width pixelsHigh:height
                   bitsPerSample:8 samplesPerPixel:1 hasAlpha:NO isPlanar:NO
                  colorSpaceName:NSCalibratedWhiteColorSpace bytesPerRow:0 bitsPerPixel:8];
    float maximum = 0.0F;
    float minimum = 0.0F;
    if (min_max) {
        minimum = maximum = map[0];
        for (int p = 1; p < width * height; p++) {
            minimum = std::min(minimum, map[p]);
            maximum = std::max(maximum, map[p]);
        }
    } else {
        for (int p = 0; p < width * height; p++) maximum = std::max(maximum, map[p]);
    }
    const float range = maximum - minimum;
    for (int y = 0; y < height; y++) {
        unsigned char* row = rep.bitmapData + static_cast<size_t>(y) * rep.bytesPerRow;
        for (int x = 0; x < width; x++) {
            const float v = range > 1.0e-12F
                ? std::min(std::max((map[y * width + x] - minimum) / range, 0.0F), 1.0F) : 0.0F;
            row[x] = static_cast<unsigned char>(v * 255.0F + 0.5F);
        }
    }
    NSImage* image = [[NSImage alloc] initWithSize:NSMakeSize(width, height)];
    [image addRepresentation:rep];
    return image;
}

@interface FeatureGridView : NSView
- (void)setPanel:(int)slot title:(NSString*)title maps:(const float*)maps
           shape:(const handwriting::TensorShape&)shape minMax:(BOOL)minMax;
@end

@implementation FeatureGridView {
    NSString* _titles[9];
    NSString* _details[9];
    NSArray<NSImage*>* _tiles[9];
    int _rows[9];
    int _columns[9];
}
- (BOOL)isFlipped { return YES; }
- (void)setFrameSize:(NSSize)size {
    [super setFrameSize:size];
    [self setNeedsDisplay:YES];
}
// slot = satir*3 + sutun. Satir/sutun dizilimi: 16 -> 4x4, 32 -> 4x8, 64 -> 8x8.
- (void)setPanel:(int)slot title:(NSString*)title maps:(const float*)maps
           shape:(const handwriting::TensorShape&)shape minMax:(BOOL)minMax {
    int rows = 0, columns = 0;
    if (shape.channels == 16) { rows = 4; columns = 4; }
    else if (shape.channels == 32) { rows = 4; columns = 8; }
    else if (shape.channels == 64) { rows = 8; columns = 8; }
    else {
        columns = std::max(1, static_cast<int>(std::ceil(std::sqrt(static_cast<double>(shape.channels)))));
        rows = (shape.channels + columns - 1) / columns;
    }
    NSMutableArray<NSImage*>* tiles = [NSMutableArray arrayWithCapacity:shape.channels];
    for (int c = 0; c < shape.channels; c++) {
        [tiles addObject:FeatureMapGrayImage(
            maps + static_cast<size_t>(c) * shape.height * shape.width, shape.width, shape.height, minMax)];
    }
    _titles[slot] = title;
    _details[slot] = [NSString stringWithFormat:@"%d Feature Maps | %d×%d",
                      shape.channels, shape.height, shape.width];
    _tiles[slot] = tiles;
    _rows[slot] = rows;
    _columns[slot] = columns;
    [self setNeedsDisplay:YES];
}
- (void)drawRect:(NSRect)dirtyRect {
    [[NSColor colorWithWhite:0.07 alpha:1] setFill];
    NSRectFill(self.bounds);
    NSGraphicsContext.currentContext.imageInterpolation = NSImageInterpolationNone;   // en yakin komsu

    const CGFloat margin = 16, panelGap = 16, header = 54, padding = 12, tileGap = 2;
    const CGFloat panelW = (NSWidth(self.bounds) - 2 * margin - 2 * panelGap) / 3.0;
    const CGFloat panelH = (NSHeight(self.bounds) - 2 * margin - 2 * panelGap) / 3.0;

    NSMutableParagraphStyle* center = [[NSMutableParagraphStyle alloc] init];
    center.alignment = NSTextAlignmentCenter;
    NSDictionary* titleAttrs = @{NSFontAttributeName: [NSFont boldSystemFontOfSize:16],
        NSForegroundColorAttributeName: NSColor.whiteColor, NSParagraphStyleAttributeName: center};
    NSDictionary* detailAttrs = @{NSFontAttributeName: [NSFont systemFontOfSize:12],
        NSForegroundColorAttributeName: [NSColor colorWithWhite:0.7 alpha:1],
        NSParagraphStyleAttributeName: center};

    for (int slot = 0; slot < 9; slot++) {
        if (!_tiles[slot]) continue;                       // POOL3 yok: bos birakilir
        const NSRect panel = NSMakeRect(margin + (slot % 3) * (panelW + panelGap),
                                        margin + (slot / 3) * (panelH + panelGap), panelW, panelH);
        [[NSColor colorWithWhite:0.12 alpha:1] setFill];
        NSBezierPath* frame = [NSBezierPath bezierPathWithRoundedRect:panel xRadius:6 yRadius:6];
        [frame fill];
        [[NSColor colorWithWhite:0.3 alpha:1] setStroke];
        [frame stroke];
        [_titles[slot] drawInRect:NSMakeRect(panel.origin.x, panel.origin.y + 9, panelW, 20)
                   withAttributes:titleAttrs];
        [_details[slot] drawInRect:NSMakeRect(panel.origin.x, panel.origin.y + 31, panelW, 16)
                    withAttributes:detailAttrs];

        const int rows = _rows[slot], columns = _columns[slot];
        const CGFloat areaW = panelW - 2 * padding, areaH = panelH - header - padding;
        CGFloat tile = std::floor(std::min((areaW - (columns - 1) * tileGap) / columns,
                                           (areaH - (rows - 1) * tileGap) / rows));
        tile = std::max<CGFloat>(tile, 1.0);
        const CGFloat gridW = columns * tile + (columns - 1) * tileGap;
        const CGFloat gridH = rows * tile + (rows - 1) * tileGap;
        const CGFloat originX = std::floor(panel.origin.x + (panelW - gridW) / 2.0);
        const CGFloat originY = std::floor(panel.origin.y + header + (areaH - gridH) / 2.0);
        for (NSUInteger c = 0; c < _tiles[slot].count; c++) {
            const NSRect r = NSMakeRect(originX + (c % columns) * (tile + tileGap),
                                        originY + (c / columns) * (tile + tileGap), tile, tile);
            [_tiles[slot][c] drawInRect:r fromRect:NSZeroRect operation:NSCompositingOperationCopy
                               fraction:1.0 respectFlipped:YES
                                  hints:@{NSImageHintInterpolation: @(NSImageInterpolationNone)}];
        }
    }
}
@end

@interface FeatureMapWindowController : NSWindowController
- (void)showLayersFromModel:(const handwriting::CNN&)model modeName:(NSString*)modeName;
@end

@implementation FeatureMapWindowController {
    NSScrollView* _scroll;
    FeatureGridView* _grid;
}
static const CGFloat kGridMinWidth = 1080;    // bunun altinda kaydirma cubugu devreye girer
static const CGFloat kGridMinHeight = 900;

- (instancetype)init {
    NSWindow* window = [[NSWindow alloc]
        initWithContentRect:NSMakeRect(80, 60, 1280, 920)
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskResizable
                    backing:NSBackingStoreBuffered defer:NO];
    self = [super initWithWindow:window];
    if (self) {
        window.title = @"Katman Çıktıları — Conv / ReLU / Pool Feature Map'leri";
        window.minSize = NSMakeSize(520, 420);
        _scroll = [[NSScrollView alloc] initWithFrame:window.contentView.bounds];
        _scroll.autoresizingMask = NSViewWidthSizable | NSViewHeightSizable;
        _scroll.hasVerticalScroller = YES;
        _scroll.hasHorizontalScroller = YES;
        _scroll.autohidesScrollers = YES;
        _scroll.drawsBackground = YES;
        _scroll.backgroundColor = [NSColor colorWithWhite:0.07 alpha:1];
        _grid = [[FeatureGridView alloc] initWithFrame:NSMakeRect(0, 0, kGridMinWidth, kGridMinHeight)];
        _scroll.documentView = _grid;
        [window.contentView addSubview:_scroll];
        // Pencere buyudukce izgara gorunen alani doldurur; kucukse minimum boyutta kalir ve kayar.
        _scroll.contentView.postsFrameChangedNotifications = YES;
        __weak FeatureMapWindowController* weakSelf = self;
        [[NSNotificationCenter defaultCenter]
            addObserverForName:NSViewFrameDidChangeNotification object:_scroll.contentView
                         queue:nil usingBlock:^(NSNotification*) { [weakSelf fitGrid]; }];
        [self fitGrid];
    }
    return self;
}
- (void)fitGrid {
    const NSSize visible = _scroll.contentView.bounds.size;
    [_grid setFrameSize:NSMakeSize(std::max(visible.width, kGridMinWidth),
                                   std::max(visible.height, kGridMinHeight))];
}
- (void)showLayersFromModel:(const handwriting::CNN&)model modeName:(NSString*)modeName {
    for (int stage = 0; stage < 3; stage++) {
        NSString* index = [NSString stringWithFormat:@"%d", stage + 1];
        const handwriting::TensorShape shape = model.conv_output_shape(stage);
        [_grid setPanel:stage title:[@"CONV" stringByAppendingString:index]
                   maps:model.conv_output(stage) shape:shape minMax:YES];
        [_grid setPanel:3 + stage title:[@"RELU" stringByAppendingString:index]
                   maps:model.relu_output(stage) shape:shape minMax:NO];
        if (stage < 2) {
            [_grid setPanel:6 + stage title:[@"POOL" stringByAppendingString:index]
                       maps:model.pool_output(stage) shape:model.pool_output_shape(stage) minMax:NO];
        }
    }
    self.window.title = [NSString stringWithFormat:
        @"Katman Çıktıları (%@) — Conv / ReLU / Pool Feature Map'leri", modeName];
    [self fitGrid];
    [self showWindow:nil];
    [self.window makeKeyAndOrderFront:nil];
}
@end

struct MacTrainingContext {
    __unsafe_unretained MacController* controller;
    int totalEpochs;
};

@interface MacController : NSObject <NSApplicationDelegate>
// "gui <model>" ile verilen model; bos ise varsayilan model kullanilir.
@property(nonatomic, copy) NSString* initialModelPath;
@property(nonatomic, copy) NSString* initialLetterModelPath;
- (void)receiveEpoch:(const handwriting::EpochReport&)report total:(int)total;
- (void)loadHistoryForModelPath:(NSString*)modelPath;
- (void)finishTraining:(NSString*)modelPath result:(NSDictionary*)report;
- (void)showTestReport:(NSDictionary*)report;
- (void)runTest:(id)sender;
- (void)selectTestClass:(id)sender;
- (void)saveTestReport:(id)sender;
@end

@implementation MacController {
    NSWindow* _window;
    NSTextField* _configField;
    NSTextField* _modelField;
    NSTextField* _statusLabel;
    NSTextField* _predictionLabel;
    NSTextView* _logView;
    NSProgressIndicator* _progress;
    NSPopUpButton* _modePopup;
    NSButton* _trainButton;
    NSButton* _stopButton;
    NSButton* _testButton;
    NSWindow* _testReportWindow;
    NSDictionary* _testReport;
    NSTextView* _testDetail;
    NSPopUpButton* _testClassPopup;
    NSScrollView* _testGraphScroll;
    TestErrorGraphView* _testGraph;
    DrawingCanvasView* _canvas;
    LossGraphView* _lossGraph;
    FeatureMapWindowController* _featureWindow;
    // Indeks 0: rakam agi, indeks 1: harf agi. Her ag kendi model/config yoluna sahiptir.
    handwriting::CNN* _models[2];
    string* _classNames[2];
    int _classCount[2];
    NSString* _configPaths[2];
    NSString* _modelPaths[2];
    string _preprocessing;
    atomic<bool> _cancelRequested;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        for (int i = 0; i < 2; i++) {
            _models[i] = nullptr;
            _classNames[i] = nullptr;
            _classCount[i] = 0;
        }
        _configPaths[0] = handwriting::ns_string(handwriting::project_file("config/digit.ini"));
        _configPaths[1] = handwriting::ns_string(handwriting::project_file("config/letter.ini"));
        _modelPaths[0] = handwriting::ns_string(handwriting::project_file("handwriting_digit.model"));
        _modelPaths[1] = handwriting::ns_string(handwriting::project_file("handwriting_letter.model"));
        _cancelRequested.store(false);
        _featureWindow = [[FeatureMapWindowController alloc] init];
    }
    return self;
}
- (void)dealloc {
    for (int i = 0; i < 2; i++) {
        delete _models[i];
        delete[] _classNames[i];
    }
}
- (int)mode { return _modePopup.indexOfSelectedItem == 1 ? 1 : 0; }
- (NSTextField*)label:(NSString*)text frame:(NSRect)frame {
    NSTextField* label = [NSTextField labelWithString:text];
    label.frame = frame;
    return label;
}
- (NSButton*)button:(NSString*)title frame:(NSRect)frame action:(SEL)action {
    NSButton* button = [NSButton buttonWithTitle:title target:self action:action];
    button.frame = frame;
    button.bezelStyle = NSBezelStyleRounded;
    return button;
}
- (void)applicationDidFinishLaunching:(NSNotification*)notification {
    _window = [[NSWindow alloc]
        initWithContentRect:NSMakeRect(80, 60, 1180, 820)
                  styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable |
                            NSWindowStyleMaskMiniaturizable | NSWindowStyleMaskResizable
                    backing:NSBackingStoreBuffered defer:NO];
    _window.title = @"CNN El Yazısı — Eğitim, Tahmin ve Feature Map";
    NSView* content = _window.contentView;

    [content addSubview:[self label:@"Config:" frame:NSMakeRect(20, 776, 60, 24)]];
    _configField = [[NSTextField alloc] initWithFrame:NSMakeRect(82, 772, 875, 28)];
    _configField.stringValue = _configPaths[0];
    [content addSubview:_configField];
    [content addSubview:[self button:@"Seç…" frame:NSMakeRect(970, 771, 90, 30)
                                action:@selector(selectConfig:)]];

    [content addSubview:[self label:@"Model:" frame:NSMakeRect(20, 738, 60, 24)]];
    _modelField = [[NSTextField alloc] initWithFrame:NSMakeRect(82, 734, 875, 28)];
    _modelField.stringValue = _modelPaths[0];
    [content addSubview:_modelField];
    [content addSubview:[self button:@"Yükle" frame:NSMakeRect(970, 733, 90, 30)
                                action:@selector(loadModelAction:)]];

    _trainButton = [self button:@"Eğitimi Başlat" frame:NSMakeRect(20, 686, 150, 36)
                         action:@selector(startTraining:)];
    [content addSubview:_trainButton];
    _stopButton = [self button:@"Eğitimi Durdur" frame:NSMakeRect(180, 686, 150, 36)
                        action:@selector(stopTraining:)];
    _stopButton.enabled = NO;
    [content addSubview:_stopButton];
    _testButton = [self button:@"Test Et" frame:NSMakeRect(20,175,135,32)
                         action:@selector(runTest:)];
    [content addSubview:_testButton];
    [content addSubview:[self button:@"Temizle" frame:NSMakeRect(340, 686, 105, 36)
                                action:@selector(clearCanvas:)]];
    [content addSubview:[self button:@"Tahmin Et" frame:NSMakeRect(455, 686, 115, 36)
                                action:@selector(predict:)]];
    _modePopup = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(580, 687, 210, 34)];
    [_modePopup addItemsWithTitles:@[@"Rakam ağı (0–9)", @"Harf ağı (A–Z / a–z)"]];
    _modePopup.target = self;
    _modePopup.action = @selector(modeChanged:);
    [content addSubview:_modePopup];
    _statusLabel = [self label:@"Durum: Hazır" frame:NSMakeRect(805, 690, 350, 25)];
    [content addSubview:_statusLabel];

    _progress = [[NSProgressIndicator alloc] initWithFrame:NSMakeRect(20, 655, 1135, 18)];
    _progress.indeterminate = NO;
    _progress.minValue = 0; _progress.maxValue = 100;
    [content addSubview:_progress];

    [content addSubview:[self label:@"Çizim alanı" frame:NSMakeRect(20, 620, 150, 24)]];
    _canvas = [[DrawingCanvasView alloc] initWithFrame:NSMakeRect(20, 325, 290, 290)];
    [content addSubview:_canvas];
    _predictionLabel = [self label:@"Model eğitildikten veya yüklendikten sonra tahmin yapabilirsiniz."
                                  frame:NSMakeRect(20, 220, 290, 100)];
    _predictionLabel.lineBreakMode = NSLineBreakByWordWrapping;
    _predictionLabel.maximumNumberOfLines = 6;
    [content addSubview:_predictionLabel];

    _lossGraph = [[LossGraphView alloc] initWithFrame:NSMakeRect(330, 385, 825, 230)];
    [content addSubview:_lossGraph];
    NSScrollView* logScroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(330, 35, 825, 330)];
    logScroll.hasVerticalScroller = YES;
    logScroll.borderType = NSBezelBorder;
    _logView = [[NSTextView alloc] initWithFrame:logScroll.bounds];
    _logView.editable = NO;
    _logView.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular];
    _logView.textColor = NSColor.whiteColor;
    _logView.backgroundColor = [NSColor colorWithWhite:0.08 alpha:1.0];
    logScroll.documentView = _logView;
    [content addSubview:logScroll];
    [content addSubview:[self label:@"Eğitim günlüğü" frame:NSMakeRect(330, 365, 180, 20)]];

    [_window makeKeyAndOrderFront:nil];
    [NSApp activateIgnoringOtherApps:YES];
    // Komut satirinda model verildiyse, dosya bulunamasa da hatasi gosterilsin.
    NSString* explicitPaths[2] = {self.initialModelPath, self.initialLetterModelPath};
    for (int i = 0; i < 2; i++) {
        if (explicitPaths[i].length > 0) {
            _modelPaths[i] = explicitPaths[i];
        } else if (!filesystem::exists(_modelPaths[i].UTF8String)) {
            continue;
        }
        NSString* error = nil;
        if (![self loadModelAtPath:_modelPaths[i] mode:i error:&error]) {
            [self appendLog:[(i == 0 ? @"Rakam modeli yüklenemedi: " : @"Harf modeli yüklenemedi: ")
                stringByAppendingString:error ? error : @"Bilinmeyen hata"]];
        }
    }
    _modelField.stringValue = _modelPaths[0];
}
- (BOOL)applicationShouldTerminateAfterLastWindowClosed:(NSApplication*)sender { return YES; }
- (void)appendLog:(NSString*)text {
    NSString* line = [text stringByAppendingString:@"\n"];
    NSDictionary* attributes = @{
        NSForegroundColorAttributeName: NSColor.whiteColor,
        NSFontAttributeName: [NSFont monospacedSystemFontOfSize:12
                                                       weight:NSFontWeightRegular]
    };
    [_logView.textStorage appendAttributedString:
        [[NSAttributedString alloc] initWithString:line attributes:attributes]];
    [_logView scrollRangeToVisible:NSMakeRange(_logView.string.length, 0)];
}
- (void)setBusy:(BOOL)busy {
    _trainButton.enabled = !busy;
    _stopButton.enabled = busy;
    _configField.enabled = !busy;
    _modePopup.enabled = !busy;
    _testButton.enabled = !busy;
}
- (void)showTestReport:(NSDictionary*)report {
    _testReport = report;
    [_testReportWindow close];
    _testReportWindow = [[NSWindow alloc] initWithContentRect:NSMakeRect(100,100,1090,680)
        styleMask:NSWindowStyleMaskTitled | NSWindowStyleMaskClosable
        backing:NSBackingStoreBuffered defer:NO];
    [_testReportWindow setReleasedWhenClosed:NO];
    _testReportWindow.title = @"Test Sonuçları — Sınıf Bazlı Hata Analizi";
    NSView* content = _testReportWindow.contentView;
    NSTextField* summary = [self label:report[@"summary"] frame:NSMakeRect(18,570,1054,94)];
    summary.maximumNumberOfLines = 5;
    summary.lineBreakMode = NSLineBreakByWordWrapping;
    summary.font = [NSFont systemFontOfSize:14 weight:NSFontWeightMedium];
    [content addSubview:summary];
    [content addSubview:[self label:@"Sınıf bazlı doğruluk / hata grafiği"
                              frame:NSMakeRect(18,540,410,24)]];
    _testGraphScroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(18,18,430,520)];
    _testGraphScroll.hasVerticalScroller = YES;
    _testGraphScroll.borderType = NSBezelBorder;
    _testGraph = [[TestErrorGraphView alloc]
        initWithFrame:NSMakeRect(0,0,_testGraphScroll.contentSize.width,510)];
    _testGraphScroll.documentView = _testGraph;
    [content addSubview:_testGraphScroll];
    _testClassPopup = [[NSPopUpButton alloc] initWithFrame:NSMakeRect(463,538,310,30)];
    for (NSDictionary* group in report[@"groups"]) {
        [_testClassPopup addItemWithTitle:group[@"title"]];
    }
    _testClassPopup.target = self;
    _testClassPopup.action = @selector(selectTestClass:);
    [content addSubview:_testClassPopup];
    [content addSubview:[self button:@"Raporu Kaydet…" frame:NSMakeRect(872,538,200,30)
                                 action:@selector(saveTestReport:)]];
    NSScrollView* scroll = [[NSScrollView alloc] initWithFrame:NSMakeRect(463,18,609,516)];
    scroll.hasVerticalScroller = YES;
    scroll.borderType = NSBezelBorder;
    _testDetail = [[NSTextView alloc] initWithFrame:NSMakeRect(0,0,scroll.contentSize.width,scroll.contentSize.height)];
    _testDetail.editable = NO;
    _testDetail.verticallyResizable = YES;
    _testDetail.horizontallyResizable = NO;
    _testDetail.autoresizingMask = NSViewWidthSizable;
    _testDetail.textContainer.widthTracksTextView = YES;
    _testDetail.textContainer.containerSize = NSMakeSize(scroll.contentSize.width, CGFLOAT_MAX);
    _testDetail.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular];
    scroll.documentView = _testDetail;
    [content addSubview:scroll];
    [_testClassPopup selectItemAtIndex:0];
    [self selectTestClass:nil];
    [_testReportWindow center];
    [_testReportWindow makeKeyAndOrderFront:nil];
}
- (void)selectTestClass:(id)sender {
    const NSInteger i = _testClassPopup.indexOfSelectedItem;
    NSArray<NSDictionary*>* groups = _testReport[@"groups"];
    if (i < 0 || static_cast<NSUInteger>(i) >= groups.count) return;
    NSDictionary* group = groups[static_cast<NSUInteger>(i)];
    _testGraph.labels = group[@"labels"];
    _testGraph.errors = group[@"errors"];
    const CGFloat height = std::max<CGFloat>(_testGraphScroll.contentSize.height,
                                             36.0+23.0*_testGraph.labels.count);
    [_testGraph setFrameSize:NSMakeSize(_testGraphScroll.contentSize.width,height)];
    [_testGraph setNeedsDisplay:YES];
    [_testGraphScroll.contentView scrollToPoint:NSZeroPoint];
    [_testGraphScroll reflectScrolledClipView:_testGraphScroll.contentView];
    _testDetail.string = group[@"table"];
    _testDetail.font = [NSFont monospacedSystemFontOfSize:12 weight:NSFontWeightRegular];
    [_testDetail scrollRangeToVisible:NSMakeRange(0,0)];
}
- (void)saveTestReport:(id)sender {
    if (!_testReport) return;
    NSSavePanel* panel = [NSSavePanel savePanel];
    panel.nameFieldStringValue = @"cnn_test_report.txt";
    if ([panel runModal] != NSModalResponseOK) return;
    NSMutableString* report = [NSMutableString stringWithString:_testReport[@"summary"]];
    for (NSDictionary* group in _testReport[@"groups"]) {
        [report appendFormat:@"\n\n%@\n",group[@"table"]];
    }
    for (NSString* detail in _testReport[@"details"])
        [report appendFormat:@"\n----------------------------------------\n%@\n",detail];
    NSError* error = nil;
    if (![report writeToURL:panel.URL atomically:YES encoding:NSUTF8StringEncoding error:&error])
        [self appendLog:[@"Test raporu kaydedilemedi: " stringByAppendingString:error.localizedDescription]];
    else [self appendLog:[@"Test raporu kaydedildi: " stringByAppendingString:panel.URL.path]];
}
- (void)runTest:(id)sender {
    const string modelPath = _modelField.stringValue.UTF8String;
    const string configPath = _configField.stringValue.UTF8String;
    [self setBusy:YES];
    _stopButton.enabled = NO;
    _statusLabel.stringValue = @"Durum: Test verisi hazırlanıyor…";
    [self appendLog:@"Kayıtlı model ile test başlatıldı."];
    __weak MacController* weakSelf = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED,0), ^{
        @autoreleasepool {
            MacController* strongSelf = weakSelf;
            if (!strongSelf) return;
            handwriting::Dataset* all=nullptr;
            handwriting::Dataset* training=nullptr;
            handwriting::Dataset* validation=nullptr;
            handwriting::Dataset* test=nullptr;
            string* names=nullptr;
            try {
                unique_ptr<handwriting::AppConfig> config(handwriting::load_config(configPath));
                int classes=0;
                string preprocessing;
                unique_ptr<handwriting::CNN> model(handwriting::CNN::load(modelPath,names,classes,preprocessing));
                if (classes != config->architecture.output_classes)
                    throw runtime_error("Model ve config sinif sayilari uyusmuyor");
                if (config->test_source_count > 0) {
                    test = handwriting::load_sources(config->test_sources,config->test_source_count,classes);
                } else {
                    if (config->training_source_count <= 0) throw runtime_error("Config veri kaynagi icermiyor");
                    handwriting::prepare_data(*config,all,training,validation,test);
                }
                delete training; training=nullptr;
                delete validation; validation=nullptr;
                if (!test) throw runtime_error("Test veri seti olusturulamadi");
                dispatch_async(dispatch_get_main_queue(), ^{
                    strongSelf->_statusLabel.stringValue = @"Durum: Test çalışıyor…";
                });
                NSDictionary* report = handwriting::make_test_report(*model,names,*test);
                delete test; test=nullptr;
                delete[] names; names=nullptr;
                dispatch_async(dispatch_get_main_queue(), ^{
                    [strongSelf setBusy:NO];
                    strongSelf->_statusLabel.stringValue = @"Durum: Test tamamlandı";
                    [strongSelf appendLog:report[@"summary"]];
                    [strongSelf showTestReport:report];
                });
            } catch (const exception& error) {
                delete all; delete training; delete validation; delete test; delete[] names;
                NSString* message = handwriting::ns_string(error.what());
                dispatch_async(dispatch_get_main_queue(), ^{
                    [strongSelf setBusy:NO];
                    strongSelf->_statusLabel.stringValue = @"Durum: Test hatası";
                    [strongSelf appendLog:[@"Test hatası: " stringByAppendingString:message]];
                });
            }
        }
    });
}

// Menu degisince alanlar secili agin varsayilan config ve model yoluna doner;
// elle girilen yollar baska agin alanina tasinmaz.
- (void)modeChanged:(id)sender {
    const int mode = [self mode];
    _configPaths[mode] = handwriting::ns_string(handwriting::project_file(
        mode == 0 ? "config/digit.ini" : "config/letter.ini"));
    _modelPaths[mode] = handwriting::ns_string(handwriting::project_file(
        mode == 0 ? "handwriting_digit.model" : "handwriting_letter.model"));
    _configField.stringValue = _configPaths[mode];
    _modelField.stringValue = _modelPaths[mode];
    [_lossGraph resetGraph];
    _logView.string = @"";
    if (_models[mode] && filesystem::exists(_modelPaths[mode].UTF8String)) {
        [self loadHistoryForModelPath:_modelPaths[mode]];
    }
    _statusLabel.stringValue = _models[mode] ? @"Durum: Model hazır" : @"Durum: Bu ağ için model yüklenmedi";
}
- (void)selectConfig:(id)sender {
    NSOpenPanel* panel = [NSOpenPanel openPanel];
    if ([panel runModal] == NSModalResponseOK) {
        _configField.stringValue = panel.URL.path;
    }
}
- (BOOL)loadModelAtPath:(NSString*)path mode:(int)mode error:(NSString**)errorText {
    handwriting::CNN* replacement = nullptr;
    string* names = nullptr;
    int count = 0;
    string preprocessing;
    try {
        replacement = handwriting::CNN::load(path.UTF8String, names, count, preprocessing);
        if (count != (mode == 0 ? 10 : 26)) {
            throw runtime_error(mode == 0 ? "Bu model 10 cikisli rakam agi degil"
                                          : "Bu model 26 cikisli harf agi degil");
        }
        delete _models[mode]; delete[] _classNames[mode];
        _models[mode] = replacement; _classNames[mode] = names; _classCount[mode] = count;
        _preprocessing = preprocessing;
        _modelPaths[mode] = path;
        if ([self mode] == mode) {
            _modelField.stringValue = path;
            _statusLabel.stringValue = @"Durum: Model yüklendi";
            [self loadHistoryForModelPath:path];
        }
        [self appendLog:[@"Model yüklendi: " stringByAppendingString:path]];
        return YES;
    } catch (const exception& error) {
        delete replacement; delete[] names;
        if (errorText) {
            *errorText = handwriting::ns_string(error.what());
        }
        return NO;
    }
}
- (void)loadHistoryForModelPath:(NSString*)modelPath {
    const string historyPath =
        handwriting::history_path_for_model(modelPath.UTF8String);
    if (!filesystem::exists(historyPath)) {
        return;
    }
    handwriting::EpochReport* reports = nullptr;
    int count = 0;
    try {
        reports = handwriting::load_training_history(historyPath, count);
        [_lossGraph resetGraph];
        [self appendLog:[@"Eğitim geçmişi yüklendi: "
            stringByAppendingString:handwriting::ns_string(historyPath)]];
        for (int i = 0; i < count; i++) {
            [_lossGraph addTrainingLoss:reports[i].training_loss
                         validationLoss:reports[i].validation_loss];
            // Eğitim sırasındaki günlük satırıyla aynı biçim.
            [self appendLog:[NSString stringWithFormat:
                @"Epoch %d/%d | train loss=%.6f, doğruluk=%.2f%% | val loss=%.6f, doğruluk=%.2f%%",
                reports[i].epoch, count, reports[i].training_loss, reports[i].training_accuracy,
                reports[i].validation_loss, reports[i].validation_accuracy]];
        }
        _progress.doubleValue = 100;
        delete[] reports;
    } catch (const exception& error) {
        delete[] reports;
        [self appendLog:[@"Eğitim geçmişi okunamadı: "
            stringByAppendingString:handwriting::ns_string(error.what())]];
    }
}
- (void)loadModelAction:(id)sender {
    _logView.string = @"";
    NSString* error = nil;
    if (![self loadModelAtPath:_modelField.stringValue mode:[self mode] error:&error]) {
        _statusLabel.stringValue = [@"Model hatası: "
            stringByAppendingString:(error ? error : @"Bilinmeyen hata")];
    }
}
- (void)clearCanvas:(id)sender { [_canvas clearCanvas]; }
- (void)stopTraining:(id)sender {
    _cancelRequested.store(true);
    _stopButton.enabled = NO;
    _statusLabel.stringValue = @"Durum: Eğitim durduruluyor…";
}
- (void)startTraining:(id)sender {
    [self setBusy:YES];
    [_lossGraph resetGraph];
    _logView.string = @"";
    _progress.doubleValue = 0;
    _cancelRequested.store(false);
    const int trainMode = [self mode];
    const string configPath = _configField.stringValue.UTF8String;
    __weak MacController* weakSelf = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        MacController* strongSelf = weakSelf;
        if (!strongSelf) {
            return;
        }
        handwriting::AppConfig* config = nullptr;
        handwriting::Dataset* all = nullptr;
        handwriting::Dataset* training = nullptr;
        handwriting::Dataset* validation = nullptr;
        handwriting::Dataset* test = nullptr;
        handwriting::CNN* model = nullptr;
        string* names = nullptr;
        handwriting::EpochReport* reports = nullptr;
        try {
            config = handwriting::load_config(configPath);
            if (config->architecture.output_classes != (trainMode == 0 ? 10 : 26)) {
                throw runtime_error(trainMode == 0
                    ? "Rakam agi icin config output_classes=10 olmali"
                    : "Harf agi icin config output_classes=26 olmali");
            }
            if (config->training_source_count == 0) {
                throw runtime_error("Config en az bir train_source icermeli");
            }
            dispatch_async(dispatch_get_main_queue(), ^{
                [strongSelf appendLog:@"Veriler yükleniyor ve %80/%10/%10 ayrılıyor…"];
                strongSelf->_statusLabel.stringValue = @"Durum: Veri hazırlanıyor…";
            });
            handwriting::prepare_data(*config, all, training, validation, test);
            if (config->test_source_count > 0) {
                delete test; test = nullptr;
                test = handwriting::load_sources(config->test_sources, config->test_source_count,
                                                  config->architecture.output_classes);
            }
            names = handwriting::load_class_names(config->class_names_path,
                                                   config->architecture.output_classes);
            model = new handwriting::CNN(config->architecture, config->training.shuffle_seed);
            const string splitText = handwriting::describe_split(*config, *training,
                                                                 *validation, *test);
            dispatch_async(dispatch_get_main_queue(), ^{
                [strongSelf appendLog:handwriting::ns_string(splitText)];
                strongSelf->_statusLabel.stringValue = @"Durum: Eğitim başladı";
            });
            MacTrainingContext context{strongSelf, config->training.epochs};
            int reportCount = 0;
            reports = handwriting::Trainer::train(*model, *training, validation,
                config->training, reportCount,
                [](const handwriting::EpochReport& report, void* raw) {
                    MacTrainingContext* context = static_cast<MacTrainingContext*>(raw);
                    [context->controller receiveEpoch:report total:context->totalEpochs];
                }, &context, nullptr, nullptr, &strongSelf->_cancelRequested);
            NSDictionary* report = handwriting::save_and_test(*config, *model, names,
                                                               reports, reportCount, *test);
            const string modelPath = config->model_path;
            delete[] reports; reports = nullptr;
            delete model; model = nullptr;
            delete[] names; names = nullptr;
            delete training; training = nullptr;
            delete validation; validation = nullptr;
            delete test; test = nullptr;
            delete config; config = nullptr;
            dispatch_async(dispatch_get_main_queue(), ^{
                [strongSelf finishTraining:handwriting::ns_string(modelPath)
                                    result:report];
            });
        } catch (const exception& error) {
            const string message = error.what();
            delete[] reports; delete model; delete[] names;
            delete all; delete training; delete validation; delete test; delete config;
            dispatch_async(dispatch_get_main_queue(), ^{
                [strongSelf showTrainingError:handwriting::ns_string(message)];
            });
        }
    });
}
- (void)finishTraining:(NSString*)modelPath result:(NSDictionary*)report {
    _progress.doubleValue = 100;
    [self setBusy:NO];
    // Model yuklenince gecmis epoch satirlari gunlukte yeniden yazilir; tekrar olmasin diye temizle.
    _logView.string = @"";
    NSString* loadError = nil;
    [self loadModelAtPath:modelPath mode:[self mode] error:&loadError];
    [self appendLog:report[@"summary"]];
    _statusLabel.stringValue = @"Durum: Eğitim tamamlandı";
    [self showTestReport:report];
}
- (void)showTrainingError:(NSString*)message {
    [self setBusy:NO];
    _statusLabel.stringValue = _cancelRequested.load()
        ? @"Durum: Eğitim durduruldu"
        : [@"Hata: " stringByAppendingString:message];
    [self appendLog:_statusLabel.stringValue];
}
- (void)receiveEpoch:(const handwriting::EpochReport&)report total:(int)total {
    const handwriting::EpochReport copy = report;
    dispatch_async(dispatch_get_main_queue(), ^{
        [self->_lossGraph addTrainingLoss:copy.training_loss
                           validationLoss:copy.validation_loss];
        self->_progress.doubleValue = 100.0 * copy.epoch / total;
        NSString* text = [NSString stringWithFormat:
            @"Epoch %d/%d | train loss=%.6f, doğruluk=%.2f%% | val loss=%.6f, doğruluk=%.2f%%",
            copy.epoch, total, copy.training_loss, copy.training_accuracy,
            copy.validation_loss, copy.validation_accuracy];
        self->_statusLabel.stringValue = text;
        [self appendLog:text];
    });
}
// Son tahminin feature map'lerini kaydet ve pencerede goster (secili agin katmanlari).
- (void)showFeatureMaps {
    const int mode = [self mode];
    const string directory = handwriting::project_file(mode == 0 ? "feature_maps/digit" : "feature_maps/letter");
    handwriting::FeatureMapExporter::export_all(*_models[mode], directory, "last_prediction");
    [_featureWindow showLayersFromModel:*_models[mode]
                               modeName:(mode == 0 ? @"Rakam" : @"Harf")];
    [self appendLog:[@"Feature map penceresi açıldı: "
                        stringByAppendingString:handwriting::ns_string(directory)]];
}
- (void)predict:(id)sender {
    const int mode = [self mode];
    if (!_models[mode]) {
        _predictionLabel.stringValue = mode == 0
            ? @"Önce rakam ağını eğitin veya yükleyin."
            : @"Önce harf ağını eğitin veya yükleyin.";
        return;
    }
    try {
        float* input = handwriting::preprocess_canvas(_canvas->pixels,
                                                       kCanvasPixels, kCanvasPixels);
        const float* probabilities = _models[mode]->forward(input);
        delete[] input;
        const bool letters = mode == 1;
        const int begin = 0, end = _classCount[mode];

        int top[3] = {-1, -1, -1};
        handwriting::find_top_three(probabilities, begin, end, top);
        _predictionLabel.stringValue = handwriting::format_predictions(
            probabilities, begin, end, top, _classNames[mode], letters);

        [self showFeatureMaps];
    } catch (const exception& error) {
        _predictionLabel.stringValue = [@"Tahmin hatası: "
            stringByAppendingString:handwriting::ns_string(error.what())];
    }
}
@end

namespace handwriting {

int run_drawing_ui(const string& initial_digit_model_path,
                   const string& initial_letter_model_path) {
    @autoreleasepool {
        NSApplication* app = [NSApplication sharedApplication];
        app.activationPolicy = NSApplicationActivationPolicyRegular;
        MacController* controller = [[MacController alloc] init];
        controller.initialModelPath = ns_string(initial_digit_model_path);
        controller.initialLetterModelPath = ns_string(initial_letter_model_path);
        app.delegate = controller;
        [app run];
    }
    return 0;
}

}  // namespace handwriting
