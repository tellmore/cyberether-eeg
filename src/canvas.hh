#pragma once
#include <algorithm>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <objidl.h>
#include <gdiplus.h>
#ifdef ERROR
#undef ERROR
#endif
#else
#include <CoreGraphics/CoreGraphics.h>
#include <CoreText/CoreText.h>
#endif

namespace EEG {
// Both backends draw into the same top-down, premultiplied RGBA texture.
class Canvas {
#ifdef _WIN32
    struct Session {
        ULONG_PTR token{};
        Session() {
            Gdiplus::GdiplusStartupInput input;
            if (Gdiplus::GdiplusStartup(&token, &input, nullptr) != Gdiplus::Ok)
                throw std::runtime_error("Cannot initialize Windows drawing.");
        }
        ~Session() { Gdiplus::GdiplusShutdown(token); }
    } session;
    Gdiplus::Bitmap bitmap;
    Gdiplus::Graphics graphics;
    Gdiplus::Font font{L"Segoe UI", 17, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel};
    Gdiplus::Font smallFont{L"Segoe UI", 13, Gdiplus::FontStyleRegular, Gdiplus::UnitPixel};
    static std::wstring widen(const std::string& value) {
        int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), nullptr, 0);
        std::wstring wide(n > 0 ? n : 0, L'\0');
        if (n > 0) MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), wide.data(), n);
        return wide;
    }
    Gdiplus::Color fill{255, 255, 255, 255}, strokeColorValue{255, 255, 255, 255};
    Gdiplus::GraphicsPath path;
    Gdiplus::PointF cursor{};
    std::vector<Gdiplus::GraphicsState> states;
    static Gdiplus::Color color(double r, double g, double b, double a) {
        auto byte = [](double v) { return BYTE(std::clamp(v, 0., 1.) * 255 + .5); };
        // GDI+ uses BGRA memory; swap red and blue to produce CyberEther RGBA.
        return {byte(a), byte(b), byte(g), byte(r)};
    }
#else
    CGContextRef context = nullptr;
    CTFontRef font = nullptr, smallFont = nullptr;
    // Caller releases the returned line.
    CTLineRef makeLine(const std::string& value, bool compact) const {
        auto str = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(value.data()),
            value.size(), kCFStringEncodingUTF8, false);
        if (!str) return nullptr;
        const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
        const void* vals[] = {compact ? smallFont : font, kCFBooleanTrue};
        auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        auto attributed = CFAttributedStringCreate(nullptr, str, attrs);
        auto row = CTLineCreateWithAttributedString(attributed);
        CFRelease(attributed); CFRelease(attrs); CFRelease(str);
        return row;
    }
#endif
public:
    // Draws into `width` x `height` device pixels at `pixels` (rows `stride` bytes apart). All
    // coordinates are in points: one point is `scale` device pixels.
    Canvas(uint8_t* pixels, int width, int height, int stride = 0, double scale = 1)
#ifdef _WIN32
        : bitmap(width, height, stride ? stride : width * 4, PixelFormat32bppPARGB, pixels), graphics(&bitmap)
#endif
    {
        if (!stride) stride = width * 4;
#ifdef _WIN32
        if (bitmap.GetLastStatus() != Gdiplus::Ok || graphics.GetLastStatus() != Gdiplus::Ok)
            throw std::runtime_error("Cannot create Windows trace canvas.");
        graphics.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        graphics.SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit);
        graphics.ScaleTransform(float(scale), float(scale));
#else
        auto space = CGColorSpaceCreateDeviceRGB();
        context = CGBitmapContextCreate(pixels, width, height, 8, stride, space,
            CGBitmapInfo(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        font = CTFontCreateWithName(CFSTR("Helvetica"), 17, nullptr);
        smallFont = CTFontCreateWithName(CFSTR("Helvetica"), 13, nullptr);
        if (!context || !font || !smallFont) {
            if (context) CGContextRelease(context);
            if (font) CFRelease(font);
            if (smallFont) CFRelease(smallFont);
            throw std::runtime_error("Cannot create Mac trace canvas.");
        }
        CGContextTranslateCTM(context, 0, height);
        CGContextScaleCTM(context, scale, -scale);
#endif
    }
    Canvas(const Canvas&) = delete;
    Canvas& operator=(const Canvas&) = delete;
    ~Canvas() {
#ifndef _WIN32
        CGContextRelease(context);
        CFRelease(font);
        CFRelease(smallFont);
#endif
    }
    void fillColor(double r, double g, double b, double a) {
#ifdef _WIN32
        fill = color(r, g, b, a);
#else
        CGContextSetRGBFillColor(context, r, g, b, a);
#endif
    }
    void strokeColor(double r, double g, double b, double a) {
#ifdef _WIN32
        strokeColorValue = color(r, g, b, a);
#else
        CGContextSetRGBStrokeColor(context, r, g, b, a);
#endif
    }
    void fillRect(double x, double y, double w, double h) {
#ifdef _WIN32
        Gdiplus::SolidBrush brush(fill);
        graphics.SetSmoothingMode(Gdiplus::SmoothingModeNone);
        graphics.FillRectangle(&brush, float(x), float(y), float(w), float(h));
        graphics.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
#else
        CGContextFillRect(context, CGRectMake(x, y, w, h));
#endif
    }
    void moveTo(double x, double y) {
#ifdef _WIN32
        path.StartFigure();
        cursor = {float(x), float(y)};
#else
        CGContextMoveToPoint(context, x, y);
#endif
    }
    void lineTo(double x, double y) {
#ifdef _WIN32
        Gdiplus::PointF next{float(x), float(y)};
        path.AddLine(cursor, next);
        cursor = next;
#else
        CGContextAddLineToPoint(context, x, y);
#endif
    }
    void stroke() {
#ifdef _WIN32
        Gdiplus::Pen pen(strokeColorValue, 1.f);
        graphics.DrawPath(&pen, &path);
        path.Reset();
#else
        CGContextStrokePath(context);
#endif
    }
    void save() {
#ifdef _WIN32
        states.push_back(graphics.Save());
#else
        CGContextSaveGState(context);
#endif
    }
    void restore() {
#ifdef _WIN32
        graphics.Restore(states.back());
        states.pop_back();
#else
        CGContextRestoreGState(context);
#endif
    }
    void clip(double x, double y, double w, double h) {
#ifdef _WIN32
        graphics.SetClip(Gdiplus::RectF(float(x), float(y), float(w), float(h)), Gdiplus::CombineModeIntersect);
#else
        CGContextClipToRect(context, CGRectMake(x, y, w, h));
#endif
    }
    void flush() {
#ifdef _WIN32
        graphics.Flush(Gdiplus::FlushIntentionSync);
#else
        CGContextFlush(context);
#endif
    }
    // Draws a top-down, premultiplied RGBA image of w x h pixels into the rectangle (x, y, dw, dh)
    // in points, without smoothing.
    void image(const uint8_t* rgba, int w, int h, double x, double y, double dw, double dh) {
        if (w <= 0 || h <= 0) return;
#ifdef _WIN32
        // The target canvas stores RGBA by handing GDI+ red/blue-swapped colors (see color()), so
        // pass the RGBA source as is: GDI+ reads it with the same swap and writes it back unchanged.
        Gdiplus::Bitmap source(w, h, w * 4, PixelFormat32bppPARGB, const_cast<uint8_t*>(rgba));
        const auto interpolation = graphics.GetInterpolationMode();
        const auto offset = graphics.GetPixelOffsetMode();
        graphics.SetInterpolationMode(Gdiplus::InterpolationModeNearestNeighbor);
        graphics.SetPixelOffsetMode(Gdiplus::PixelOffsetModeHalf);
        graphics.DrawImage(&source, Gdiplus::RectF(float(x), float(y), float(dw), float(dh)));
        graphics.SetInterpolationMode(interpolation);
        graphics.SetPixelOffsetMode(offset);
#else
        auto provider = CGDataProviderCreateWithData(nullptr, rgba, size_t(w) * h * 4, nullptr);
        auto space = CGColorSpaceCreateDeviceRGB();
        auto picture = CGImageCreate(w, h, 8, 32, size_t(w) * 4, space,
            CGBitmapInfo(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big, provider, nullptr, false,
            kCGRenderingIntentDefault);
        CGColorSpaceRelease(space);
        CGDataProviderRelease(provider);
        if (!picture) return;
        // The context is flipped (y down); flip back locally so the image is upright.
        CGContextSaveGState(context);
        CGContextSetInterpolationQuality(context, kCGInterpolationNone);
        CGContextTranslateCTM(context, x, y + dh);
        CGContextScaleCTM(context, 1, -1);
        CGContextDrawImage(context, CGRectMake(0, 0, dw, dh), picture);
        CGContextRestoreGState(context);
        CGImageRelease(picture);
#endif
    }
    // Draws UTF-8 text with its baseline at y. `compact` selects the 13 px annotation font.
    void text(double x, double y, const std::string& value, bool compact = false) {
#ifdef _WIN32
        auto wide = widen(value);
        if (wide.empty()) return;
        auto& f = compact ? smallFont : font;
        Gdiplus::SolidBrush brush(fill);
        graphics.DrawString(wide.data(), int(wide.size()), &f,
                            Gdiplus::PointF(float(x), float(y - (compact ? 13 : 17))), &brush);
#else
        auto row = makeLine(value, compact);
        if (!row) return;
        CGContextSetTextMatrix(context, CGAffineTransformMakeScale(1, -1));
        CGContextSetTextPosition(context, x, y);
        CTLineDraw(row, context);
        CFRelease(row);
#endif
    }
    // Advance width of text in pixels, for laying out labels without overlap.
    double textWidth(const std::string& value, bool compact = false) {
#ifdef _WIN32
        auto wide = widen(value);
        if (wide.empty()) return 0;
        Gdiplus::RectF bounds;
        graphics.MeasureString(wide.data(), int(wide.size()), compact ? &smallFont : &font,
                               Gdiplus::PointF(0, 0), &bounds);
        return bounds.Width;
#else
        auto row = makeLine(value, compact);
        if (!row) return 0;
        double width = CTLineGetTypographicBounds(row, nullptr, nullptr, nullptr);
        CFRelease(row);
        return width;
#endif
    }
};
} // namespace EEG
