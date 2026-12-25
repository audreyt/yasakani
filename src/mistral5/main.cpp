// SPDX-License-Identifier: Apache-2.0
// YASAKANI single-stream Nano. Basalt's MIT model libraries supply the pack,
// tokenizer, CPU expert pool and GPU math. The decode scheduler lives here.
#include "protocol.hpp"
#include "prefix.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/core/device.hpp"
#include "basalt/core/model_file.hpp"
#include "basalt/kernels/wait_abort.hpp"
#include "basalt/models/builtin.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/program/model_registry.hpp"
#include "basalt/program/tokenizer.hpp"

#include <filesystem>
#include <memory>

namespace yskn::nano {
namespace fs = std::filesystem;

struct Options {
    std::string model, prompt, log, kv = "int8";
    std::vector<std::string> images;
    bool server = false, inspect = false, tokenize = false, frozen = false, vision = false;
    int context = 32768, limit = 512, workers = 0, prefix = 0;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--serve") o.server = true;
        else if (key == "--diag-tier-frozen") o.frozen = true;
        else if (key == "--gpu-plan") o.inspect = true;
        else if (key == "--tokenize") o.tokenize = true;
        else if (key == "--vision") o.vision = true;
        else {
            if (++i == argc) throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[i];
            if (key == "--model") o.model = value;
            else if (key == "--prompt") o.prompt = value;
            else if (key == "--image") o.images.push_back(value);
            else if (key == "--draft-log") o.log = value;
            else if (key == "--max-context") o.context = number<int>(value);
            else if (key == "--max-new") o.limit = number<int>(value);
            else if (key == "--workers") o.workers = number<int>(value);
            else if (key == "--prefix-cache") o.prefix = number<int>(value);
            else if (key == "--kv") o.kv = value;
            else if (key != "--gpu" || value != "0") throw std::invalid_argument("unsupported option: " + key + " " + value);
        }
    }
    if (o.model.empty() || (!o.inspect && (o.server == !o.prompt.empty() || (o.server && o.tokenize))))
        throw std::invalid_argument("use --model PACK and either --prompt TEXT [--tokenize] or --serve");
    if (!o.images.empty() && (!o.vision || o.server || o.inspect))
        throw std::invalid_argument("--image requires --vision and --prompt");
    if (o.images.size() > max_images)
        throw std::invalid_argument("at most 4 --image files are supported");
    if ((o.kv != "int8" && o.kv != "fp8") || o.context < 1024 || o.context > 1048576 ||
        o.limit < 1 || o.workers < 0 || o.workers > 256 || o.prefix < 0)
        throw std::invalid_argument("invalid KV format, context, token limit, prefix cache or worker count");
    return o;
}

std::string section(const basalt::core::ModelFile& file, const char* name) {
    std::vector<uint8_t> bytes;
    std::string err;
    if (!file.read(name, bytes, err) || bytes.empty()) throw std::runtime_error(std::string(name) + ": " + err);
    return {bytes.begin(), bytes.end()};
}

class Text {
    basalt::program::Tokenizer codec_;
    std::string img_pad_;
public:
    Token eos;
    Token img = -1;
    Text(const basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter, bool vision) {
        const auto pre = adapter.pretokenizer();
        codec_.set_pretokenize(pre.split);
        codec_.set_ignore_merges(pre.ignore_merges);
        const std::string vocab = section(file, "tokenizer/vocab.json");
        std::string err;
        if (!codec_.load(vocab, section(file, "tokenizer/merges.txt"),
                         section(file, "tokenizer/token_type.json"), err)) throw std::runtime_error(err);
        std::vector<Token> end;
        if (!codec_.encode("</s>", true, {}, {}, end, err) || end.size() != 1 || !codec_.is_special(end.front()))
            throw std::runtime_error("no single end-of-turn token");
        eos = end.front();
        if (vision) {
            img_pad_ = adapter.token_names().image_pad;
            std::vector<Token> imgs;
            if (img_pad_.empty() || !codec_.encode(img_pad_, true, {}, {}, imgs, err) ||
                imgs.size() != 1 || !codec_.is_special(imgs.front()))
                throw std::runtime_error("no single image placeholder token");
            img = imgs.front();
        }
    }
    int size() const { return static_cast<int>(codec_.vocab_size()); }
    std::vector<Token> chat(const std::string& body, size_t n_images = 0) {
        std::vector<Token> ids;
        std::string err;
        std::string prefix = "<s>[INST]";
        for (size_t i = 0; i < n_images; ++i) prefix += img_pad_;
        const auto end = prefix.size() + body.size();
        if (!codec_.encode(prefix + body + "[/INST]", true, {{prefix.size(), end}},
                           {prefix.size(), end}, ids, err)) throw std::runtime_error(err);
        return ids;
    }
    void write(Tokens rows) const {
        for (Token t : rows) {
            if (t < 0 || t >= size()) throw std::runtime_error("invalid sampled ID");
            if (t != eos) std::cout << codec_.token_bytes(t);
        }
        std::cout.flush();
    }
};

struct MemoryGuard {
    MemoryGuard() { basalt::platform::start_memory_watchdog(1ull << 30); }
    ~MemoryGuard() { basalt::platform::stop_memory_watchdog(); }
};

void load(const Options& o, const basalt::model::ModelAdapter& adapter, basalt::model::Started& started) {
    MemoryGuard guard;
    const auto info = basalt::core::device_info();
    if (!basalt::kernels::wait_abort_try_init()) throw std::runtime_error("cannot initialize GPU wait guard");
    const auto data = fs::path(basalt::platform::install_root()) / "data";
    basalt::model::LoadRequest req;
    req.paths = {o.model};
    req.gpus.cards.emplace_back();
    auto& gpu = req.gpus.cards.front();
    gpu.info.name = info.name;
    gpu.info.cc_major = info.cc_major;
    gpu.info.cc_minor = info.cc_minor;
    gpu.info.vram = info.total_bytes;
    req.max_context = o.context;
    req.kv = o.kv;
    req.spec = 4;
    req.draft = true;
    req.vision = o.vision;
    req.diag_tier_frozen = o.frozen;
    req.pool_workers = o.workers;
    req.profile_dir = (data / "profiles").string();
    req.expert_profile = req.profile_dir + "/mistral5-72x512.prof";
    if (!fs::exists(req.expert_profile) || !fs::exists(data / "draft-vocab/mistral5-mtp.txt"))
        throw std::runtime_error("missing Nano routing profile or draft vocabulary under " + data.string());
    require(adapter.start(req, started));
    require(started.sessions.front()->prepare());
}

int run(const Options& o) {
    basalt::models::register_builtin_models();
    basalt::core::ModelFile file;
    std::string err;
    if (!file.open(o.model, err) || !file.load_meta(err) || !file.register_gguf_view(err))
        throw std::runtime_error("cannot read pack: " + err);
    const auto id = basalt::program::identify_pack(file);
    if (id.model != "Mistral-5-Nano" || id.quant != "MXFP4")
        throw std::invalid_argument("expected Mistral-5-Nano MXFP4, got " + id.model + " " + id.quant);
    const auto* adapter = basalt::model::find_adapter("mistral5");
    if (!adapter) throw std::runtime_error("no Nano compute library");
    const basalt::GgufFile meta(o.model);
    if (const auto why = adapter->validate(meta); !why.empty()) throw std::runtime_error(why);
    if (o.inspect) {
        std::printf("{\"arch\":\"%s\",\"model\":\"%s\",\"quant\":\"%s\"}\n",
                    adapter->arch(), id.model.c_str(), id.quant.c_str());
        return 0;
    }
    Text text(file, *adapter, o.vision);
    Request request;
    if (!o.server) {
        request.prompt = text.chat(o.prompt, o.images.size());
        request.limit = o.limit;
        if (!o.images.empty()) {
            std::vector<size_t> offsets;
            for (size_t i = 0; i < request.prompt.size(); ++i) {
                if (request.prompt[i] == text.img) offsets.push_back(i);
            }
            if (offsets.size() != o.images.size())
                throw std::runtime_error("image placeholder count mismatch");
            size_t total_bytes = 0;
            request.images.reserve(o.images.size());
            for (size_t i = 0; i < o.images.size(); ++i) {
                auto bytes = read_image_file(o.images[i], max_image_bytes - total_bytes);
                total_bytes += bytes.size();
                request.images.push_back({offsets[i], std::move(bytes)});
            }
            validate_request_images(request.prompt, request.images, o.vision, text.img);
        }
        if (o.tokenize) {
            for (size_t i = 0; i < request.prompt.size(); ++i)
                std::printf("%s%d", i ? "," : "", request.prompt[i]);
            std::puts("");
            return 0;
        }
    }
    basalt::model::Started started;
    load(o, *adapter, started);
    const auto desc = started.model->desc();
    if (desc.n_vocab != text.size()) throw std::runtime_error("model/tokenizer size mismatch");
    if (o.vision && desc.n_embd <= 0) throw std::runtime_error("invalid model embedding width");
    const auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close)> log(nullptr, close);
    if (!o.log.empty()) {
        log.reset(std::fopen(o.log.c_str(), "wx"));
        if (!log) throw std::runtime_error("cannot create draft log: " + o.log);
    }
    Engine engine{*started.sessions.front(), o.context, text.eos, log.get(),
                  o.vision, text.img, static_cast<int>(desc.n_embd)};
    Prefix prefix(engine.session, static_cast<size_t>(o.prefix) << 20);
    if (o.server && o.prefix) engine.prefix = &prefix;
    std::fprintf(stderr, "YASAKANI Nano: %s, %s KV, %d context, %d verify rows%s\n",
                 id.quant.c_str(), o.kv.c_str(), engine.context, engine.session.max_verify_window(),
                 engine.vision ? ", vision" : "");
    if (o.server) {
        std::string bus;
        if (!basalt::core::device_pci_bus_id(0, bus)) throw std::runtime_error("GPU bus unavailable");
        std::printf("INFO quant=%s gpus=%s\n", id.quant.c_str(), bus.c_str());
        serve(engine, text.size());
    } else {
        generate(engine, request, [&](Tokens rows) { text.write(rows); });
        std::cout << '\n';
    }
    return 0;
}
}  // namespace yskn::nano

int main(int argc, char** argv) try {
    if (argc == 2 && std::string_view(argv[1]) == "--help") {
        std::puts("yskn_nano --model PACK (--prompt TEXT [--image FILE ...] [--tokenize] [--max-new N] | --serve)\n"
                  "          [--vision] [--max-context N] [--kv int8|fp8] [--gpu 0] [--workers N] [--draft-log FILE]\n"
                  "          [--prefix-cache MIB]  read only what is new in a prompt; RAM for conversations that wait\n"
                  "          [--diag-tier-frozen]  fix expert placement for numerical parity checks");
        return 0;
    }
    return yskn::nano::run(yskn::nano::parse(argc, argv));
} catch (const std::exception& e) {
    std::fprintf(stderr, "yskn_nano: %s\n", e.what());
    return 1;
}
