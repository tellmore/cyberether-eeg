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
    CTFontRef font = nullptr;
#endif
public:
    Canvas(uint8_t* pixels, int width, int height)
#ifdef _WIN32
        : bitmap(width, height, width * 4, PixelFormat32bppPARGB, pixels), graphics(&bitmap)
#endif
    {
#ifdef _WIN32
        if (bitmap.GetLastStatus() != Gdiplus::Ok || graphics.GetLastStatus() != Gdiplus::Ok)
            throw std::runtime_error("Cannot create Windows trace canvas.");
        graphics.SetSmoothingMode(Gdiplus::SmoothingModeAntiAlias);
        graphics.SetTextRenderingHint(Gdiplus::TextRenderingHintAntiAliasGridFit);
#else
        auto space = CGColorSpaceCreateDeviceRGB();
        context = CGBitmapContextCreate(pixels, width, height, 8, width * 4, space,
            CGBitmapInfo(kCGImageAlphaPremultipliedLast) | kCGBitmapByteOrder32Big);
        CGColorSpaceRelease(space);
        font = CTFontCreateWithName(CFSTR("Helvetica"), 17, nullptr);
        if (!context || !font) {
            if (context) CGContextRelease(context);
            if (font) CFRelease(font);
            throw std::runtime_error("Cannot create Mac trace canvas.");
        }
        CGContextTranslateCTM(context, 0, height);
        CGContextScaleCTM(context, 1, -1);
#endif
    }
    Canvas(const Canvas&) = delete;
    Canvas& operator=(const Canvas&) = delete;
    ~Canvas() {
#ifndef _WIN32
        CGContextRelease(context);
        CFRelease(font);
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
    void text(double x, double y, const std::string& value) {
#ifdef _WIN32
        int n = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), nullptr, 0);
        if (!n) return;
        std::wstring wide(n, L'\0');
        MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, value.data(), int(value.size()), wide.data(), n);
        Gdiplus::SolidBrush brush(fill);
        graphics.DrawString(wide.data(), n, &font, Gdiplus::PointF(float(x), float(y - 17)), &brush);
#else
        auto str = CFStringCreateWithBytes(nullptr, reinterpret_cast<const UInt8*>(value.data()),
            value.size(), kCFStringEncodingUTF8, false);
        if (!str) return;
        const void* keys[] = {kCTFontAttributeName, kCTForegroundColorFromContextAttributeName};
        const void* vals[] = {font, kCFBooleanTrue};
        auto attrs = CFDictionaryCreate(nullptr, keys, vals, 2, &kCFTypeDictionaryKeyCallBacks, &kCFTypeDictionaryValueCallBacks);
        auto attributed = CFAttributedStringCreate(nullptr, str, attrs);
        auto row = CTLineCreateWithAttributedString(attributed);
        CGContextSetTextMatrix(context, CGAffineTransformMakeScale(1, -1));
        CGContextSetTextPosition(context, x, y);
        CTLineDraw(row, context);
        CFRelease(row); CFRelease(attributed); CFRelease(attrs); CFRelease(str);
#endif
    }
};
} // namespace EEG
