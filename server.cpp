#include <dlfcn.h>
#include <iostream>
#include <string>
#include <vector>
#include <ctime>
#include "httplib.h"
#include "json.hpp"

using json = nlohmann::json;

// C-API types matching liblitert_lm_capi.so
typedef struct LiteRtLmEngineSettings LiteRtLmEngineSettings;
typedef struct LiteRtLmEngine LiteRtLmEngine;
typedef struct LiteRtLmSessionConfig LiteRtLmSessionConfig;
typedef struct LiteRtLmSession LiteRtLmSession;
typedef struct LiteRtLmResponses LiteRtLmResponses;
typedef struct LiteRtLmInputData { int type; const void* data; size_t size; } LiteRtLmInputData;

int main(int argc, char** argv) {
    std::string model_path = "/sdcard/Download/Qwen3-0.6B.litertlm";
    std::string backend = "cpu";
    std::string lib_path = "./liblitert_lm_capi.so";
    int port = 8080;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.rfind("--model=", 0) == 0) model_path = arg.substr(8);
        else if (arg.rfind("--backend=", 0) == 0) backend = arg.substr(10);
        else if (arg.rfind("--lib=", 0) == 0) lib_path = arg.substr(6);
        else if (arg.rfind("--port=", 0) == 0) port = std::stoi(arg.substr(7));
    }

    void* handle = dlopen(lib_path.c_str(), RTLD_NOW | RTLD_GLOBAL);
    if (!handle) {
        std::cerr << "Failed to load C-API library: " << dlerror() << "\n";
        return 1;
    }

    // Resolve LiteRT-LM C-API symbols
    auto set_log = (void(*)(int))dlsym(handle, "litert_lm_set_min_log_level");
    auto create_settings = (LiteRtLmEngineSettings*(*)(const char*, const char*, const char*, const char*))
        dlsym(handle, "litert_lm_engine_settings_create");
    auto delete_settings = (void(*)(LiteRtLmEngineSettings*))dlsym(handle, "litert_lm_engine_settings_delete");
    auto create_engine = (LiteRtLmEngine*(*)(const LiteRtLmEngineSettings*))dlsym(handle, "litert_lm_engine_create");
    auto create_session = (LiteRtLmSession*(*)(LiteRtLmEngine*, const LiteRtLmSessionConfig*))
        dlsym(handle, "litert_lm_engine_create_session");
    auto delete_session = (void(*)(LiteRtLmSession*))dlsym(handle, "litert_lm_session_delete");
    auto generate_content = (LiteRtLmResponses*(*)(LiteRtLmSession*, const LiteRtLmInputData*, size_t))
        dlsym(handle, "litert_lm_session_generate_content");
    auto get_num_candidates = (int(*)(const LiteRtLmResponses*))dlsym(handle, "litert_lm_responses_get_num_candidates");
    auto get_response_text = (const char*(*)(const LiteRtLmResponses*, int))
        dlsym(handle, "litert_lm_responses_get_response_text_at");
    auto delete_responses = (void(*)(LiteRtLmResponses*))dlsym(handle, "litert_lm_responses_delete");

    if (!create_settings || !create_engine || !create_session || !generate_content) {
        std::cerr << "Missing required symbols in liblitert_lm_capi.so\n";
        return 1;
    }

    if (set_log) set_log(2); // Suppress noisy info logs
    std::cout << "Loading model: " << model_path << " (" << backend << ")...\n";

    auto* settings = create_settings(model_path.c_str(), backend.c_str(), nullptr, nullptr);
    auto* engine = create_engine(settings);
    delete_settings(settings);

    if (!engine) {
        std::cerr << "Failed to initialize LiteRT-LM engine.\n";
        return 1;
    }
    std::cout << "Model loaded! Listening on http://127.0.0.1:" << port << "/v1\n";

    httplib::Server svr;

    svr.Get("/v1/models", [](const httplib::Request&, httplib::Response& res) {
        json body = {
            {"object", "list"},
            {"data", {{{"id", "litert-local"}, {"object", "model"}}}}
        };
        res.set_content(body.dump(), "application/json");
    });

    svr.Post("/v1/chat/completions", [&](const httplib::Request& req, httplib::Response& res) {
        try {
            auto j = json::parse(req.body);
            std::string prompt;
            for (const auto& m : j["messages"]) {
                prompt += m.value("role", "user") + ": " + m.value("content", "") + "\n";
            }
            prompt += "assistant:";

            auto* session = create_session(engine, nullptr);
            LiteRtLmInputData input{0 /* kText */, prompt.c_str(), prompt.size()};
            auto* responses = generate_content(session, &input, 1);

            std::string reply;
            if (responses && get_num_candidates(responses) > 0) {
                const char* txt = get_response_text(responses, 0);
                if (txt) reply = txt;
            }

            if (responses) delete_responses(responses);
            if (session) delete_session(session);

            json out = {
                {"id", "chatcmpl-" + std::to_string(std::time(nullptr))},
                {"object", "chat.completion"},
                {"created", std::time(nullptr)},
                {"model", j.value("model", "litert-local")},
                {"choices", {{
                    {"index", 0},
                    {"message", {{"role", "assistant"}, {"content", reply}}},
                    {"finish_reason", "stop"}
                }}}
            };
            res.set_content(out.dump(), "application/json");
        } catch (const std::exception& e) {
            res.status = 400;
            res.set_content(json({{"error", e.what()}}).dump(), "application/json");
        }
    });

    svr.listen("127.0.0.1", port);
    return 0;
}
