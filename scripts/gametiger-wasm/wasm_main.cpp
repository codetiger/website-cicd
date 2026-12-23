/**
 * WebAssembly HAL + frame-stepped runtime for the real GameTiger RP2040 C++ OS.
 *
 * Replaces only the 5 RP2040 hardware files (common.cpp, framebuffer.cpp, display.cpp,
 * keyboard.cpp, battery.cpp, main.cpp) so 100% of GameTiger/screens/* and content/*
 * compile and run unmodified in the browser.
 */
#include <emscripten/emscripten.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "core/common.h"
#include "core/display.h"
#include "core/battery.h"
#include "core/keyboard.h"

#include "screens/splashscreen.h"
#include "screens/menuscreen.h"
#include "screens/snakescreen.h"
#include "screens/gameboyscreen.h"
#include "screens/g2048screen.h"
#include "screens/tetrisscreen.h"
#include "screens/minescreen.h"
#include "screens/ticscreen.h"
#include "screens/pa2screen.h"
#include "screens/aboutscreen.h"
#include "screens/settingsscreen.h"

// ------------------------------------------------------------------ common.cpp
Color BLACKCOLOR = Color((uint16_t)0x0);
Color WHITECOLOR = Color((uint16_t)0xffff);
Color REDCOLOR = Color(255, 0, 0);
Color GREENCOLOR = Color(0, 255, 0);

Image alphanumfont = Image(Size2(alphanumfont_img_width, alphanumfont_img_height), alphanumfont_color_count, (Color*)alphanumfontPaletteColors, (uint8_t*)alphanumfontPaletteAlphas, (uint8_t*)alphanumfont_pixel_data, (uint16_t*)alphanumfontSpriteData);
Image allGameAlphaSprite = Image(Size2(allGameAlphaSpriteWidth, allGameAlphaSpriteHeight), allGameAlphaSpriteColorCount, (Color*)allGameAlphaSpritePaletteColors, (uint8_t*)allGameAlphaSpritePaletteAlphas, (uint8_t*)allGameAlphaSpritePixelData, (uint16_t*)allGameAlphaSpriteSpriteData);
Image menuSprite = Image(Size2(menuSpriteWidth, menuSpriteHeight), menuSpriteColorCount, (Color*)menuSpritePaletteColors, (uint8_t*)menuSpritePaletteAlphas, (uint8_t*)menuSpritePixelData, (uint16_t*)menuSpriteSpriteData);
Image allGameSprite = Image(Size2(allGameSpriteWidth, allGameSpriteHeight), (Color*)allGameSpritePixelData, (uint16_t*)allGameSpriteSpriteData);
Image logoSprite = Image(Size2(logoSpriteWidth, logoSpriteHeight), logoSpriteColorCount, (Color*)logoSpritePaletteColors, (uint8_t*)logoSpritePaletteAlphas, (uint8_t*)logoSpritePixelData, (uint16_t*)logoSpriteSpriteData);

static timetype g_simTimeMs = 0;

timetype getTime() {
    return g_simTimeMs;
}

uint16_t getTimeDiffMS(timetype start) {
    uint32_t diff = g_simTimeMs - start;
    return diff > 65535 ? 65535 : (uint16_t)diff;
}

// ------------------------------------------------------------- framebuffer.cpp
FrameBuffer::FrameBuffer(uint16_t width, uint16_t height) {
    this->buffer = new Color[width * height];
    std::memset(this->buffer, 0, sizeof(Color) * width * height);
}

FrameBuffer::~FrameBuffer() {
    delete[] this->buffer;
}

void FrameBuffer::clear(Color c) {
    std::fill_n(this->buffer, DISPLAY_WIDTH * DISPLAY_HEIGHT, c);
}

void FrameBuffer::setPixel(Vec2 pos, Color &c, uint8_t alpha) {
    if (alpha == 0 || pos.x < 0 || pos.x >= DISPLAY_WIDTH || pos.y < 0 || pos.y >= DISPLAY_HEIGHT)
        return;
    int index = (pos.y * DISPLAY_WIDTH) + pos.x;
    if (alpha > 250)
        this->buffer[index] = c;
    else
        this->buffer[index].mix(c, alpha);
}

void FrameBuffer::drawBitmapRow(Vec2 pos, int width, Color *c) {
    if (pos.y < 0 || pos.y >= DISPLAY_HEIGHT || width <= 0) return;
    int x0 = pos.x;
    int srcOffset = 0;
    if (x0 < 0) {
        srcOffset = -x0;
        width += x0;
        x0 = 0;
    }
    if (x0 + width > DISPLAY_WIDTH) width = DISPLAY_WIDTH - x0;
    if (width <= 0) return;
    int index = (pos.y * DISPLAY_WIDTH) + x0;
    std::memcpy(&this->buffer[index], c + srcOffset, sizeof(Color) * width);
}

void FrameBuffer::fillRect(Rect2 rect, Color &c, uint8_t alpha) {
    if (rect.x >= DISPLAY_WIDTH || rect.y >= DISPLAY_HEIGHT || rect.x + rect.w <= 0 || rect.y + rect.h <= 0)
        return;

    int x0 = std::max((int)rect.x, 0);
    int y0 = std::max((int)rect.y, 0);
    int x1 = std::min((int)rect.x + (int)rect.w, DISPLAY_WIDTH);
    int y1 = std::min((int)rect.y + (int)rect.h, DISPLAY_HEIGHT);
    int w = x1 - x0;
    if (w <= 0 || y1 <= y0) return;

    if (alpha != 255) {
        for (int y = y0; y < y1; y++)
            for (int x = x0; x < x1; x++)
                this->setPixel(Vec2(x, y), c, alpha);
    } else {
        for (int y = y0; y < y1; y++) {
            int index = (y * DISPLAY_WIDTH) + x0;
            std::fill_n(&this->buffer[index], w, c);
        }
    }
}

void FrameBuffer::hLine(Vec2 pos, int width, Color &c, uint8_t alpha) {
    this->fillRect(Rect2(pos.x, pos.y, width, 1), c, alpha);
}

void FrameBuffer::vLine(Vec2 pos, int height, Color &c, uint8_t alpha) {
    this->fillRect(Rect2(pos.x, pos.y, 1, height), c, alpha);
}

void FrameBuffer::rect(Rect2 rect, Color &c, uint8_t alpha) {
    this->hLine(Vec2(rect.x, rect.y), rect.w, c, alpha);
    this->hLine(Vec2(rect.x, rect.y + rect.h), rect.w, c, alpha);
    this->vLine(Vec2(rect.x, rect.y), rect.h, c, alpha);
    this->vLine(Vec2(rect.x + rect.w, rect.y), rect.h, c, alpha);
}

void FrameBuffer::line(Vec2 p0, Vec2 p1, Color &c, uint8_t alpha) {
    bool yLonger = false;
    int shortLen = p1.y - p0.y;
    int longLen = p1.x - p0.x;
    if (abs(shortLen) > abs(longLen)) {
        int temp = shortLen;
        shortLen = longLen;
        longLen = temp;
        yLonger = true;
    }
    int decInc = (longLen == 0) ? 0 : ((shortLen << 16) / longLen);
    if (yLonger) {
        if (longLen > 0) {
            longLen += p0.y;
            for (int j = 0x8000 + (p0.x << 16); p0.y <= longLen; ++p0.y) {
                this->setPixel(Vec2(j >> 16, p0.y), c, alpha);
                j += decInc;
            }
            return;
        }
        longLen += p0.y;
        for (int j = 0x8000 + (p0.x << 16); p0.y >= longLen; --p0.y) {
            this->setPixel(Vec2(j >> 16, p0.y), c, alpha);
            j -= decInc;
        }
        return;
    }
    if (longLen > 0) {
        longLen += p0.x;
        for (int j = 0x8000 + (p0.y << 16); p0.x <= longLen; ++p0.x) {
            this->setPixel(Vec2(p0.x, j >> 16), c, alpha);
            j += decInc;
        }
        return;
    }
    longLen += p0.x;
    for (int j = 0x8000 + (p0.y << 16); p0.x >= longLen; --p0.x) {
        this->setPixel(Vec2(p0.x, j >> 16), c, alpha);
        j -= decInc;
    }
}

void FrameBuffer::triangle(Vec2 p0, Vec2 p1, Vec2 p2, Color &c, uint8_t alpha) {
    this->line(p0, p1, c, alpha);
    this->line(p1, p2, c, alpha);
    this->line(p2, p0, c, alpha);
}

void FrameBuffer::fillTriangle(Vec2 p0, Vec2 p1, Vec2 p2, Color &c, uint8_t alpha) {
    if (p0.y == p1.y && p0.y == p2.y) return;
    if (p0.y > p1.y) std::swap(p0, p1);
    if (p0.y > p2.y) std::swap(p0, p2);
    if (p1.y > p2.y) std::swap(p1, p2);
    Unit total_height = p2.y - p0.y;
    for (Unit i = 0; i < total_height; i++) {
        bool second_half = i > p1.y - p0.y || p1.y == p0.y;
        Unit segment_height = second_half ? p2.y - p1.y : p1.y - p0.y;
        Vec2 A = p0 + ((p2 - p0) * i) / total_height;
        Vec2 B = second_half
            ? p1 + ((p2 - p1) * (i - p1.y + p0.y)) / segment_height
            : p0 + ((p1 - p0) * i) / segment_height;
        if (A.x > B.x) std::swap(A, B);
        this->hLine(Vec2(A.x, p0.y + i), B.x - A.x, c, alpha);
    }
}

// ----------------------------------------------------------------- display.cpp
static uint8_t g_rgbaBuffer[DISPLAY_WIDTH * DISPLAY_HEIGHT * 4];
static uint8_t g_brightness = 100;

Display::Display() {
    this->frameBuffer = new FrameBuffer(DISPLAY_WIDTH, DISPLAY_HEIGHT);
}

Display::~Display() {
    delete this->frameBuffer;
}

void Display::initHardware() {}
void Display::reset() {}
void Display::initDMAChannel() {}
void Display::initSequence() {}
void Display::setBrightness(uint8_t brightness) { g_brightness = brightness; }

void Display::update() {
    const Color *src = this->frameBuffer->buffer;
    uint8_t *dst = g_rgbaBuffer;
    const int count = DISPLAY_WIDTH * DISPLAY_HEIGHT;
    for (int i = 0; i < count; i++) {
        const Color c = src[i];
        uint8_t r = c.Colors.red;
        uint8_t g = c.Colors.green;
        uint8_t b = c.Colors.blue;
        dst[0] = (uint8_t)((r << 3) | (r >> 2));
        dst[1] = (uint8_t)((g << 2) | (g >> 4));
        dst[2] = (uint8_t)((b << 3) | (b >> 2));
        dst[3] = 255;
        dst += 4;
    }
}

void Display::clear(Color c) { this->frameBuffer->clear(c); }
void Display::setPixel(Vec2 pos, Color &c, uint8_t alpha) { this->frameBuffer->setPixel(pos, c, alpha); }
void Display::drawBitmapRow(Vec2 pos, int width, Color *c) { this->frameBuffer->drawBitmapRow(pos, width, c); }
void Display::fillRect(Rect2 rect, Color &c, uint8_t alpha) { this->frameBuffer->fillRect(rect, c, alpha); }
void Display::hLine(Vec2 pos, int width, Color &c, uint8_t alpha) { this->frameBuffer->hLine(pos, width, c, alpha); }
void Display::vLine(Vec2 pos, int height, Color &c, uint8_t alpha) { this->frameBuffer->vLine(pos, height, c, alpha); }
void Display::rect(Rect2 rect, Color &c, uint8_t alpha) { this->frameBuffer->rect(rect, c, alpha); }
void Display::line(Vec2 p0, Vec2 p1, Color &c, uint8_t alpha) { this->frameBuffer->line(p0, p1, c, alpha); }
void Display::triangle(Vec2 p0, Vec2 p1, Vec2 p2, Color &c, uint8_t alpha) { this->frameBuffer->triangle(p0, p1, p2, c, alpha); }
void Display::fillTriangle(Vec2 p0, Vec2 p1, Vec2 p2, Color &c, uint8_t alpha) { this->frameBuffer->fillTriangle(p0, p1, p2, c, alpha); }

// ---------------------------------------------------------------- keyboard.cpp
static bool g_keyState[KEY_COUNT] = {false};

KeyBoard::KeyBoard() {
    for (uint8_t i = 0; i < KEY_COUNT; i++)
        this->prevKeyState[i] = false;
}

KeyBoard::~KeyBoard() {}

void KeyBoard::checkKeyState(Screen *screen) {
    for (uint8_t i = 0; i < KEY_COUNT; i++) {
        bool keyState = g_keyState[i];
        if (this->prevKeyState[i] != keyState) {
            if (keyState)
                screen->keyPressed(i);
            else
                screen->keyReleased(i);
        } else if (keyState) {
            screen->keyDown(i);
        }
        this->prevKeyState[i] = keyState;
    }
}

// ----------------------------------------------------------------- battery.cpp
static uint8_t g_batteryLevel = 92;
static bool g_batteryCharging = true;

Battery::Battery() {
    this->levelCached = g_batteryLevel;
    this->lastCachedTime = 0;
}

Battery::~Battery() {}

uint8_t Battery::getLevel() {
    return g_batteryLevel;
}

bool Battery::isCharging() {
    return g_batteryCharging;
}

void Battery::drawLevel(Display *display) {
    Color c = Color(0, 0, 0);
    display->fillRect(Rect2(310, 11, 4, 6), c);
    display->rect(Rect2(280, 8, 30, 12), c);
    uint8_t level = this->getLevel();
    if (level < 20)
        c = Color(180, 0, 8);
    else if (level < 50)
        c = Color(220, 116, 8);
    else if (level > 80 && this->isCharging())
        c = Color(30, 195, 6);
    display->fillRect(Rect2(282, 10, 27 * level / 100, 9), c);
}

// --------------------------------------------------------- OS loop & WASM API
static Display *g_display = nullptr;
static Battery *g_battery = nullptr;
static KeyBoard *g_keyboard = nullptr;
static Screen *g_screen = nullptr;
static uint32_t g_highscores[64] = {0};
static bool g_shouldSwitchScreen = false;
static uint8_t g_newScreenId = 0;
static uint8_t g_newOption = 0;
static bool g_scoreDirty = false;

static void highScoreHandler(uint32_t highscore) {
    if (!g_screen) return;
    g_highscores[0] = 64;
    g_highscores[1] = 128;
    if (g_screen->screenId < 64) {
        g_highscores[g_screen->screenId] = highscore;
        g_scoreDirty = true;
    }
}

static void backHandler(int8_t menu, uint8_t option) {
    g_newScreenId = (uint8_t)menu;
    g_newOption = option;
    g_shouldSwitchScreen = true;
}

static void checkScreenSwitch() {
    if (!g_shouldSwitchScreen || !g_screen) return;

    if (g_screen->screenId == ScreenEnum::MENUSCREEN) {
        delete g_screen;
        if (g_newScreenId == ScreenEnum::SNAKESCREEN)
            g_screen = new SnakeScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::GAMEBOYSCREEN)
            g_screen = new GameBoyScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::G2048SCREEN)
            g_screen = new G2048Screen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::TETRISSCREEN)
            g_screen = new TetrisScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::MINESCREEN)
            g_screen = new MineScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::TICSCREEN)
            g_screen = new TicScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::PA2SCREEN)
            g_screen = new PixelAdventureScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::SETTINGSSCREEN)
            g_screen = new SettingsScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else if (g_newScreenId == ScreenEnum::ABOUTSCREEN)
            g_screen = new AboutScreen(*backHandler, *highScoreHandler, g_highscores[g_newScreenId], g_newOption);
        else
            g_screen = new MenuScreen(*backHandler, *highScoreHandler, 0, g_newOption);
    } else if (g_screen->screenId == ScreenEnum::SPLASHSCREEN) {
        delete g_screen;
        g_screen = new MenuScreen(*backHandler, *highScoreHandler, g_newScreenId, g_newOption);
    } else {
        delete g_screen;
        g_screen = new MenuScreen(*backHandler, *highScoreHandler, g_newScreenId >= 2 ? g_newScreenId - 2 : 0, g_newOption);
    }
    g_shouldSwitchScreen = false;
}

extern "C" {

EMSCRIPTEN_KEEPALIVE void gt_init(uint32_t seed) {
    srand(seed);
    g_simTimeMs = 0;
    std::memset(g_keyState, 0, sizeof(g_keyState));
    delete g_screen;
    delete g_keyboard;
    delete g_battery;
    delete g_display;

    g_display = new Display();
    g_display->clear(Color(255, 255, 255));
    g_display->update();
    g_battery = new Battery();
    g_keyboard = new KeyBoard();
    g_shouldSwitchScreen = false;
    g_screen = new SplashScreen(*backHandler, *highScoreHandler, 0, 1);
}

EMSCRIPTEN_KEEPALIVE void gt_reset(uint32_t seed) {
    gt_init(seed);
}

EMSCRIPTEN_KEEPALIVE void gt_set_key(uint8_t key, int down) {
    if (key < KEY_COUNT) g_keyState[key] = (down != 0);
}

EMSCRIPTEN_KEEPALIVE void gt_tick(uint16_t deltaTimeMS) {
    if (!g_screen || !g_display || !g_keyboard || !g_battery) return;
    if (deltaTimeMS > 100) deltaTimeMS = 100;
    g_simTimeMs += deltaTimeMS;

    g_screen->update(deltaTimeMS);
    g_keyboard->checkKeyState(g_screen);
    g_screen->draw(g_display);
    g_battery->drawLevel(g_display);
    g_display->update();
    checkScreenSwitch();
}

EMSCRIPTEN_KEEPALIVE const uint8_t* gt_get_rgba() {
    return g_rgbaBuffer;
}

EMSCRIPTEN_KEEPALIVE uint8_t gt_get_screen_id() {
    return g_screen ? g_screen->screenId : 0;
}

EMSCRIPTEN_KEEPALIVE void gt_set_highscore(uint8_t screenId, uint32_t score) {
    if (screenId < 64) g_highscores[screenId] = score;
}

EMSCRIPTEN_KEEPALIVE uint32_t gt_get_highscore(uint8_t screenId) {
    return screenId < 64 ? g_highscores[screenId] : 0;
}

EMSCRIPTEN_KEEPALIVE int gt_consume_score_dirty() {
    int d = g_scoreDirty ? 1 : 0;
    g_scoreDirty = false;
    return d;
}

} // extern "C"
