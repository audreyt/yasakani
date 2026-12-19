// SPDX-License-Identifier: Apache-2.0
// YASAKANI single-stream Nano. Basalt's MIT model libraries supply the pack,
// tokenizer, CPU expert pool and GPU math. The decode scheduler lives here.
#include "protocol.hpp"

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
    bool server = false, inspect = false, tokenize = false, frozen = false;
    int cache_mib = 0;
    int context = 32768, limit = 512, workers = 0, idle_context = -1;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--serve") o.server = true;
        else if (key == "--diag-tier-frozen") o.frozen = true;
        else if (key == "--gpu-plan") o.inspect = true;
        else if (key == "--tokenize") o.tokenize = true;
        else {
            if (++i == argc) throw std::invalid_argument("missing value for " + key);
            const std::string value = argv[i];
            if (key == "--model") o.model = value;
            else if (key == "--prompt") o.prompt = value;
            else if (key == "--draft-log") o.log = value;
            else if (key == "--max-context") o.context = number<int>(value);
            else if (key == "--cache-mib") o.cache_mib = number<int>(value);
            else if (key == "--idle-context") {
                o.idle_context = number<int>(value);
                if (o.idle_context < 0) throw std::invalid_argument("invalid idle context");
            }
            else if (key == "--max-new") o.limit = number<int>(value);
            else if (key == "--workers") o.workers = number<int>(value);
            else if (key == "--kv") o.kv = value;
            else if (key != "--gpu" || value != "0") throw std::invalid_argument("unsupported option: " + key + " " + value);
        }
    }
    if (o.model.empty() || (!o.inspect && (o.server == !o.prompt.empty() || (o.server && o.tokenize))))
        throw std::invalid_argument("use --model PACK and either --prompt TEXT [--tokenize] or --serve");
    if ((o.kv != "int8" && o.kv != "fp8") || o.context < 1024 || o.context > 1048576 ||
        o.limit < 1 || o.workers < 0 || o.workers > 256 || o.idle_context > o.context ||
        o.cache_mib < 0 || o.cache_mib > 65536 || (!o.server && (o.idle_context >= 0 || o.cache_mib)))
        throw std::invalid_argument("invalid KV format, context, token limit or worker count");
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
public:
    Token eos;
    Text(const basalt::core::ModelFile& file, const basalt::model::ModelAdapter& adapter) {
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
    }
    int size() const { return static_cast<int>(codec_.vocab_size()); }
    std::vector<Token> chat(const std::string& body) {
        std::vector<Token> ids;
        std::string err;
        const std::string prefix = "<s>[INST]";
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
    Text text(file, *adapter);
    Request request;
    if (!o.server) {
        request.prompt = text.chat(o.prompt);
        request.limit = o.limit;
        if (o.tokenize) {
            for (size_t i = 0; i < request.prompt.size(); ++i)
                std::printf("%s%d", i ? "," : "", request.prompt[i]);
            std::puts("");
            return 0;
        }
    }
    basalt::model::Started started;
    load(o, *adapter, started);
    if (started.model->desc().n_vocab != text.size()) throw std::runtime_error("model/tokenizer size mismatch");
    const auto close = [](FILE* file) { std::fclose(file); };
    std::unique_ptr<FILE, decltype(close)> log(nullptr, close);
    if (!o.log.empty()) {
        log.reset(std::fopen(o.log.c_str(), "wx"));
        if (!log) throw std::runtime_error("cannot create draft log: " + o.log);
    }
    Engine engine{*started.sessions.front(), o.context, text.eos, log.get()};
    engine.idle_context = o.idle_context;
    Prefix prefix;
    prefix.budget = static_cast<size_t>(o.cache_mib) << 20;
    engine.prefix = &prefix;
    std::fprintf(stderr, "YASAKANI Nano: %s, %s KV, %d context, %d verify rows\n",
                 id.quant.c_str(), o.kv.c_str(), engine.context, engine.session.max_verify_window());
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
        std::puts("yskn_nano --model PACK (--prompt TEXT [--tokenize] [--max-new N] | --serve)\n"
                  "          [--max-context N] [--kv int8|fp8] [--gpu 0] [--workers N] [--draft-log FILE]\n"
                  "          [--idle-context N]   trim unused KV after long --serve requests\n"
                  "          [--cache-mib N]      opt into one bounded RAM prefix checkpoint\n"
                  "          [--diag-tier-frozen]  fix expert placement for numerical parity checks");
        return 0;
    }
    return yskn::nano::run(yskn::nano::parse(argc, argv));
} catch (const std::exception& e) {
    std::fprintf(stderr, "yskn_nano: %s\n", e.what());
    return 1;
}
