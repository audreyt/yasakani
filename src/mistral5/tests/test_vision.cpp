// SPDX-License-Identifier: Apache-2.0
// Host tests for Mistral 5 Nano vision (validation, hex/file decoding, interleaved multimodal prefill,
// expanded prompt accounting, error recovery, and the --serve --vision pipe protocol). No GPU required.
#include "../protocol.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/core/checkpoint_transfer.hpp"

#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace basalt::kernels {
static unsigned long long g_wait_abort = 0;
unsigned long long wait_abort_code() { return g_wait_abort; }
std::string wait_abort_text(unsigned long long) { return "unexpected device timeout"; }
}  // namespace basalt::kernels
namespace basalt::core {
bool running_copy_out(const RunningState& state, uint8_t* host, std::string&) {
    host += state.head.size();
    for (const auto& region : state.regions) {
        if (region.bytes) host = static_cast<uint8_t*>(std::memcpy(host, region.dev, region.bytes)) + region.bytes;
    }
    return true;
}
bool running_copy_in(const RunningState& state, const uint8_t* host, std::string&) {
    host += state.head.size();
    for (const auto& region : state.regions) {
        if (region.bytes) {
            std::memcpy(region.dev, host, region.bytes);
            host += region.bytes;
        }
    }
    return true;
}
}  // namespace basalt::core

namespace {
using namespace yskn::nano;
using Status = basalt::model::Status;
using Call = basalt::model::Result;

constexpr Token kImgToken = 256;
constexpr Token kEosToken = 257;
constexpr int kEmbd = 4;

void check(bool ok, const char* what) {
    if (!ok) throw std::runtime_error(what);
}

template <class F>
void expect_invalid(F fn, const char* what) {
    try {
        fn();
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(std::string("expected invalid_argument: ") + what);
}

template <class F>
void expect_runtime(F fn, const char* what) {
    try {
        fn();
    } catch (const std::runtime_error&) {
        return;
    }
    throw std::runtime_error(std::string("expected runtime_error: ") + what);
}

std::string to_hex(std::span<const uint8_t> bytes) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (uint8_t b : bytes) {
        out.push_back(kHex[b >> 4]);
        out.push_back(kHex[b & 0x0f]);
    }
    return out;
}

// Minimal valid 1x1 PNG (matches PR #140 test_http.py PNG fixture).
std::vector<uint8_t> make_png(uint32_t w = 1, uint32_t h = 1) {
    std::vector<uint8_t> p = {
        0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n',
        0x00, 0x00, 0x00, 0x0d, 'I', 'H', 'D', 'R',
        static_cast<uint8_t>((w >> 24) & 0xff), static_cast<uint8_t>((w >> 16) & 0xff),
        static_cast<uint8_t>((w >> 8) & 0xff),  static_cast<uint8_t>(w & 0xff),
        static_cast<uint8_t>((h >> 24) & 0xff), static_cast<uint8_t>((h >> 16) & 0xff),
        static_cast<uint8_t>((h >> 8) & 0xff),  static_cast<uint8_t>(h & 0xff),
        0x08, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 'I', 'E', 'N', 'D', 0xae, 0x42, 0x60, 0x82,
    };
    return p;
}

// Minimal valid JPEG container with SOF0 dimensions.
std::vector<uint8_t> make_jpeg(uint16_t w = 32, uint16_t h = 16) {
    return {
        0xff, 0xd8,
        0xff, 0xe0, 0x00, 0x04, 0x00, 0x00,
        0xff, 0xc0, 0x00, 0x0b, 0x08,
        static_cast<uint8_t>((h >> 8) & 0xff), static_cast<uint8_t>(h & 0xff),
        static_cast<uint8_t>((w >> 8) & 0xff), static_cast<uint8_t>(w & 0xff),
        0x01, 0x01, 0x11, 0x00,
        0xff, 0xd9,
    };
}

struct Event {
    std::string kind;
    int64_t pos = 0;
    int count = 0;
    int64_t rows_after = 0;
    std::vector<Token> tokens;
    float sum = 0.0f;
};

struct MockVisionSession : basalt::model::ModelSession {
    bool staged = true;
    int rows_per_image = 6;
    int images_begin_calls = 0;
    int images_done_calls = 0;
    int end_prompt_calls = 0;
    int64_t last_decode_pos = -1;
    std::vector<Event> events;
    std::vector<Token> scripted_reply;
    size_t reply_cursor = 0;
    Status force_encode_status = Status::Ok;
    std::string force_encode_msg;
    bool corrupt_row_shape = false;

    void reset_trace() {
        events.clear();
        end_prompt_calls = 0;
        last_decode_pos = -1;
        reply_cursor = 0;
    }

    void images_begin(const std::vector<ImageKvHold>&) override { ++images_begin_calls; }
    void images_done() override { ++images_done_calls; }

    Call encode_image(const uint8_t* data, size_t bytes, std::vector<float>& rows, int& n_rows,
                      basalt::model::ImageGrid& grid) override {
        if (!staged) return {Status::NotImplemented, "mistral5: started without --vision"};
        if (force_encode_status != Status::Ok) return {force_encode_status, force_encode_msg};
        const auto dim = inspect_image_container({data, bytes});
        n_rows = rows_per_image;
        grid = {dim.width, dim.height};
        const size_t total = static_cast<size_t>(n_rows) * static_cast<size_t>(kEmbd);
        rows.assign(corrupt_row_shape ? total - 1 : total, 0.0f);
        const float tag = static_cast<float>((dim.width * 13 + dim.height * 7 + static_cast<int>(bytes)) % 97);
        for (size_t i = 0; i < rows.size(); ++i) rows[i] = tag + static_cast<float>(i % kEmbd);
        return {};
    }

    Call prefill_chunk(const basalt::model::PrefillRequest& p) override {
        if (p.pos == 0) reply_cursor = 0;
        Event ev;
        ev.kind = "text";
        ev.pos = p.pos;
        ev.count = p.n_tokens;
        ev.rows_after = p.rows_after;
        ev.tokens.assign(p.tokens, p.tokens + p.n_tokens);
        events.push_back(std::move(ev));
        return {};
    }

    Call prefill_embeddings(const float* rows, int n_rows, int64_t pos, basalt::model::ImageGrid) override {
        if (pos == 0) reply_cursor = 0;
        Event ev;
        ev.kind = "image";
        ev.pos = pos;
        ev.count = n_rows;
        float s = 0.0f;
        for (int i = 0; i < n_rows * kEmbd; ++i) s += rows[i];
        ev.sum = s;
        events.push_back(std::move(ev));
        return {};
    }

    void end_prompt() override { ++end_prompt_calls; }

    Call decode_window(const basalt::model::DecodeRequest& r) override {
        last_decode_pos = r.pos;
        for (int i = 0; i < r.n_tokens; ++i) {
            check(r.tokens[i] != kImgToken, "must not propose [IMG] in decode window");
            if (reply_cursor < scripted_reply.size()) {
                r.row_tokens[i] = scripted_reply[reply_cursor++];
            } else {
                r.row_tokens[i] = kEosToken;
            }
        }
        return {};
    }
};

void test_container_and_hex_validation() {
    const auto png = make_png(640, 480);
    const auto d_png = inspect_image_container(png);
    check(d_png.width == 640 && d_png.height == 480, "PNG dimensions");

    const auto jpg = make_jpeg(128, 96);
    const auto d_jpg = inspect_image_container(jpg);
    check(d_jpg.width == 128 && d_jpg.height == 96, "JPEG dimensions");

    // Dimension bomb > 64 MP rejected pre-decode
    expect_invalid([&] { inspect_image_container(make_png(10000, 10000)); }, "PNG pixel bomb");
    expect_invalid([&] { inspect_image_container(make_jpeg(9000, 9000)); }, "JPEG pixel bomb");
    expect_invalid([&] { inspect_image_container(make_png(0, 10)); }, "PNG zero width");
    expect_invalid([&] { inspect_image_container(make_jpeg(10, 0)); }, "JPEG zero height");

    // Truncated / non-PNG/JPEG rejected
    auto bad_png = png;
    bad_png.back() ^= 0xff;
    expect_invalid([&] { inspect_image_container(bad_png); }, "PNG bad trailer");
    auto bad_jpg = jpg;
    bad_jpg.pop_back();
    expect_invalid([&] { inspect_image_container(bad_jpg); }, "JPEG missing EOI");
    const std::vector<uint8_t> gif = {'G', 'I', 'F', '8', '9', 'a', 1, 0, 1, 0};
    expect_invalid([&] { inspect_image_container(gif); }, "GIF refused");

    // Hex decoder edge cases
    const std::string hex_png = to_hex(png);
    const auto dec = decode_hex_image("3:" + hex_png, max_image_bytes);
    check(dec.offset == 3 && dec.bytes == png, "hex PNG round-trip");
    expect_invalid([&] { decode_hex_image(":abcd", max_image_bytes); }, "missing offset");
    expect_invalid([&] { decode_hex_image("1:", max_image_bytes); }, "empty hex");
    expect_invalid([&] { decode_hex_image("1:abc", max_image_bytes); }, "odd hex");
    expect_invalid([&] { decode_hex_image("1:zz", max_image_bytes); }, "non-hex");
    expect_invalid([&] { decode_hex_image("1:" + hex_png, png.size() - 1); }, "byte budget exceeded");

    // File reader edge cases
    const auto stamp = static_cast<uint64_t>(std::chrono::steady_clock::now().time_since_epoch().count());
    const auto tmp = std::filesystem::temp_directory_path() / ("yskn_nano_vis_" + std::to_string(stamp) + ".png");
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(png.data()), static_cast<std::streamsize>(png.size()));
    }
    const auto loaded = read_image_file(tmp.string(), max_image_bytes);
    check(loaded == png, "read_image_file valid PNG");
    expect_invalid([&] { read_image_file(tmp.string(), png.size() - 1); }, "read_image_file budget");
    std::filesystem::remove(tmp);
    expect_invalid([&] { read_image_file(tmp.string(), max_image_bytes); }, "read_image_file missing");
}

void test_protocol_validation() {
    const std::string hex_png = to_hex(make_png(64, 32));
    const std::string hex_jpg = to_hex(make_jpeg(32, 32));

    // Stock mode (vision=false) rejects img=
    expect_invalid([&] {
        parse_request("GEN 4 img=1:" + hex_png + " 10,256,20", 300, false, -1);
    }, "img rejected when vision=false");

    // Vision mode accepts valid request
    const auto ok = parse_request("GEN 4 temperature=0 top_p=1 top_k=20 seed=1 img=1:" + hex_png +
                                  " img=3:" + hex_jpg + " 10,256,20,256,30", 300, true, kImgToken);
    check(ok.images.size() == 2 && ok.images[0].offset == 1 && ok.images[1].offset == 3, "two valid images");

    // Offset / placeholder mismatches rejected
    expect_invalid([&] {
        parse_request("GEN 4 img=2:" + hex_png + " 10,256,20", 300, true, kImgToken);
    }, "offset points to non-[IMG]");
    expect_invalid([&] {
        parse_request("GEN 4 img=2:" + hex_png + " 10,20,256", 300, true, kImgToken);
    }, "image on last prompt token");
    expect_invalid([&] {
        parse_request("GEN 4 10,256,20", 300, true, kImgToken);
    }, "unmatched [IMG] without img=");
    expect_invalid([&] {
        parse_request("GEN 4 img=1:" + hex_png + " 10,256,256,20", 300, true, kImgToken);
    }, "fewer img= than [IMG]");
    expect_invalid([&] {
        parse_request("GEN 4 img=3:" + hex_png + " img=1:" + hex_jpg + " 10,256,20,256,30", 300, true, kImgToken);
    }, "unsorted offsets");
    expect_invalid([&] {
        parse_request("GEN 4 img=1:" + hex_png + " img=1:" + hex_jpg + " 10,256,20", 300, true, kImgToken);
    }, "duplicate offsets");
    expect_invalid([&] {
        parse_request("GEN 4 img=1:" + hex_png + " img=2:" + hex_png + " img=3:" + hex_png +
                      " img=4:" + hex_png + " img=5:" + hex_png + " 10,256,256,256,256,256,20",
                      300, true, kImgToken);
    }, "more than 4 images");

    // Error line sanitization (prevents multiline or blank ERR from breaking pipe framing)
    check(sanitize_error("line1\nline2\r\nline3") == "line1 line2  line3", "newline sanitization");
    check(sanitize_error("") == "invalid request", "empty error fallback");
    check(sanitize_error("\r\n  ") == "invalid request", "whitespace-only error fallback");
}

void test_interleaved_prefill_and_recovery() {
    MockVisionSession s;
    Engine e{s, 64, kEosToken, nullptr, true, kImgToken, kEmbd};
    const auto png = make_png(64, 48);
    const auto jpg = make_jpeg(32, 32);

    // 1. Text-only path remains unchanged
    s.reset_trace();
    s.scripted_reply = {42, kEosToken};
    {
        Request q;
        q.prompt = {10, 11, 12};
        q.limit = 4;
        std::vector<Token> out;
        const auto r = generate(e, q, [&](Tokens ts) { out.insert(out.end(), ts.begin(), ts.end()); });
        check(r.prompt_tokens == 3 && r.generated == 2 && r.stopped, "text-only counts");
        check(s.events.size() == 1 && s.events[0].kind == "text" && s.events[0].pos == 0 && s.events[0].count == 2,
              "text-only prefill_chunk");
        check(s.last_decode_pos == 2 + 1 && s.images_begin_calls == 0 && s.images_done_calls == 0,
              "text-only never touches image hooks");
    }

    // 2. Single image in middle: [10, 11, [IMG], 12, 13], rows_per_image = 6 -> expanded = 10, before = 9
    s.reset_trace();
    s.rows_per_image = 6;
    s.scripted_reply = {77, kEosToken};
    {
        Request q;
        q.prompt = {10, 11, kImgToken, 12, 13};
        q.images = {{2, png}};
        q.limit = 4;
        std::vector<Token> out;
        const auto r = generate(e, q, [&](Tokens ts) { out.insert(out.end(), ts.begin(), ts.end()); });
        check(r.prompt_tokens == 10 && r.generated == 2 && r.stopped, "single-image expanded count");
        check(s.images_begin_calls == 1 && s.images_done_calls == 1 && s.end_prompt_calls == 1, "scope balance");
        check(s.events.size() == 3, "text + image + text events");
        check(s.events[0].kind == "text" && s.events[0].pos == 0 && s.events[0].count == 2 && s.events[0].rows_after == 7,
              "leading text span");
        check(s.events[1].kind == "image" && s.events[1].pos == 2 && s.events[1].count == 6,
              "image embedding block");
        check(s.events[2].kind == "text" && s.events[2].pos == 8 && s.events[2].count == 1 && s.events[2].rows_after == 0,
              "trailing text span before anchor");
        check(s.last_decode_pos == 9 + 1, "decode starts at expanded - 1");
    }

    // 3. Image at offset 0 and consecutive images: [[IMG], [IMG], 99] -> expanded = 13, before = 12
    s.reset_trace();
    s.rows_per_image = 6;
    s.scripted_reply = {kEosToken};
    {
        Request q;
        q.prompt = {kImgToken, kImgToken, 99};
        q.images = {{0, png}, {1, jpg}};
        q.limit = 2;
        const auto r = generate(e, q, [](Tokens) {});
        check(r.prompt_tokens == 13 && r.generated == 1, "offset-0 + consecutive images expanded count");
        check(s.events.size() == 2 && s.events[0].kind == "image" && s.events[0].pos == 0 &&
              s.events[1].kind == "image" && s.events[1].pos == 6, "consecutive image positions");
        check(s.last_decode_pos == 12, "decode pos after consecutive images");
    }

    // 4. Expanded prompt budget overflow refused cleanly BEFORE prefill; images_done still balanced
    s.reset_trace();
    s.rows_per_image = 60;
    {
        Request q;
        q.prompt = {10, kImgToken, 20};
        q.images = {{1, png}};
        q.limit = 5;  // unexpanded 3+5=8 <= 64, expanded 62+5=67 > 64!
        const int prev_done = s.images_done_calls;
        expect_invalid([&] { generate(e, q, [](Tokens) {}); }, "expanded prompt exceeds context");
        check(s.images_done_calls == prev_done + 1, "images_done called on budget refusal");
        check(s.events.empty(), "prefill untouched after budget refusal");
    }

    // 5. Recoverable decode error -> invalid_argument (ERR), worker recovers cleanly
    s.reset_trace();
    s.rows_per_image = 6;
    s.force_encode_status = Status::Error;
    s.force_encode_msg = "mistral5: corrupt PNG";
    {
        Request q;
        q.prompt = {10, kImgToken, 20};
        q.images = {{1, png}};
        q.limit = 2;
        const int prev_done = s.images_done_calls;
        expect_invalid([&] { generate(e, q, [](Tokens) {}); }, "recoverable decode error");
        check(s.images_done_calls == prev_done + 1 && s.events.empty(), "cleanup on decode error");
    }
    // Fatal GPU error -> runtime_error (retires worker)
    for (const char* fatal_msg : {
             "mistral5: no room on the card for the image encoder",
             "mistral5: streaming a layer: out of memory",
             "mistral5: the encoder's buffers: invalid argument",
             "mistral5: the encoder's weights: launch failure",
         }) {
        s.force_encode_status = Status::Error;
        s.force_encode_msg = fatal_msg;
        Request q;
        q.prompt = {10, kImgToken, 20};
        q.images = {{1, png}};
        q.limit = 2;
        const int prev_done = s.images_done_calls;
        expect_runtime([&] { generate(e, q, [](Tokens) {}); }, fatal_msg);
        check(s.images_done_calls == prev_done + 1, "cleanup on fatal encode error");
    }
    // Corrupt encoder output shape -> runtime_error
    s.force_encode_status = Status::Ok;
    s.corrupt_row_shape = true;
    {
        Request q;
        q.prompt = {10, kImgToken, 20};
        q.images = {{1, png}};
        q.limit = 2;
        expect_runtime([&] { generate(e, q, [](Tokens) {}); }, "inconsistent encoder shape");
    }
    s.corrupt_row_shape = false;

    // 6. Follow-up valid request succeeds after prior refusals
    s.reset_trace();
    s.rows_per_image = 6;
    s.scripted_reply = {55, kEosToken};
    {
        Request q;
        q.prompt = {10, kImgToken, 20};
        q.images = {{1, png}};
        q.limit = 4;
        const auto r = generate(e, q, [](Tokens) {});
        check(r.prompt_tokens == 8 && r.generated == 2, "worker recovers after refusals");
    }
    // 7. History lookup never reads out of bounds when expanded > prompt.size() and never proposes [IMG]
    s.reset_trace();
    s.rows_per_image = 12;
    // Prompt has repeating prefix [30, 31, 32, 33, 34, 35, kImgToken, 30, 31, 32, 33, 34, 35]
    // After generating [31, 32, 33, 34, 35], history would see kImgToken next — decode must never propose kImgToken!
    s.scripted_reply = {31, 32, 33, 34, 35, 88, kEosToken};
    {
        Request q;
        q.prompt = {30, 31, 32, 33, 34, 35, kImgToken, 30};
        q.images = {{6, png}};
        q.limit = 10;
        const auto r = generate(e, q, [](Tokens) {});
        check(r.prompt_tokens == 19 && r.generated == 7 && r.stopped, "history safe across [IMG] boundary");
    }
}

void test_serve_pipe_protocol() {
    MockVisionSession s;
    s.rows_per_image = 6;
    s.scripted_reply = {65, kEosToken};
    Engine e{s, 1024, kEosToken, nullptr, true, kImgToken, kEmbd};
    const std::string hex_png = to_hex(make_png(32, 32));

    const std::string input =
        "GEN 4 temperature=0 top_p=1 top_k=20 seed=1 img=1:" + hex_png + " 10,256,20\n"
        "GEN 4 img=0:" + hex_png + " 10,20\n"
        "GEN 2 temperature=0 top_p=1 top_k=20 seed=1 10,20\n"
        "QUIT\n";

    std::istringstream lines(input);
    std::string line;
    std::getline(lines, line);
    const auto q1 = parse_request(line, 300, e.vision, e.img_token);
    const auto r1 = generate(e, q1, [](Tokens) {});
    check(r1.prompt_tokens == 8 && r1.generated == 2 && r1.stopped, "pipe turn 1 expanded DONE count");

    std::getline(lines, line);
    expect_invalid([&] { parse_request(line, 300, e.vision, e.img_token); }, "pipe turn 2 invalid img offset");

    std::getline(lines, line);
    s.scripted_reply = {66, kEosToken};
    const auto q3 = parse_request(line, 300, e.vision, e.img_token);
    const auto r3 = generate(e, q3, [](Tokens) {});
    check(r3.prompt_tokens == 2 && r3.generated == 2 && r3.stopped, "pipe turn 3 recovery");
}

}  // namespace

int main(int argc, char** argv) try {
    // Optional --serve mock worker mode compatible with tools/nano/serve.py for end-to-end HTTP integration tests.
    bool serve_mode = false;
    bool vision = false;
    int context = 1024;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--serve") serve_mode = true;
        else if (arg == "--vision") vision = true;
        else if ((arg == "--max-context" || arg == "--kv" || arg == "--model") && i + 1 < argc) {
            const std::string val = argv[++i];
            if (arg == "--max-context") context = number<int>(val);
        } else {
            throw std::invalid_argument("unsupported test_nano_vision option: " + arg);
        }
    }
    if (serve_mode) {
        MockVisionSession s;
        s.staged = vision;
        s.rows_per_image = 6;
        s.scripted_reply = {'O', 'K', kEosToken};
        Engine e{s, context, kEosToken, nullptr, vision, vision ? kImgToken : -1, kEmbd};
        serve(e, 300);
        return 0;
    }

    test_container_and_hex_validation();
    test_protocol_validation();
    test_interleaved_prefill_and_recovery();
    test_serve_pipe_protocol();
    std::puts("PASS: Nano vision container/hex bounds, protocol validation, interleaved multimodal prefill and recovery");
    return 0;
} catch (const std::exception& ex) {
    std::fprintf(stderr, "Nano vision test: %s\n", ex.what());
    return 1;
}
