// Browser/WASM session driver over the same inspection::Session as native combat_lab.
#include "apps/combat_inspector/inspection.hpp"
#include "infra/inference/web/predict.hpp"
#include <emscripten.h>
#include <optional>
#include <stdexcept>

extern "C" EMSCRIPTEN_KEEPALIVE const char* session_json(const char* input) {
    static std::string response;
    static std::optional<stsrl::inspection::Session> session;
    try {
        auto command = nlohmann::json::parse(input);
        const auto op = command.at("op").get<std::string>();
        if (op == "init") {
            const auto encoding = stsrl::nn::encoding_from_name(command.at("encoding").get<std::string>());
            session.emplace(encoding, [](auto requests) {
                return stsrl::infra::web_predict(requests, stsrl::nn::width);
            });
            response = nlohmann::json{{"ok", true}}.dump();
        } else {
            if (!session) throw std::logic_error{"session not initialized; send op \"init\" first"};
            if (op == "open") {
                // Parse saved states only in C++: JavaScript numbers cannot represent uint64 RNG states.
                for (auto& tree : command.at("trees"))
                    if (tree.contains("state_json"))
                        tree["state"] = nlohmann::json::parse(tree.at("state_json").get<std::string>());
            }
            response = session->run(command).dump();
        }
    } catch (const std::exception& error) {
        response = nlohmann::json{{"error", error.what()}}.dump();
    }
    return response.c_str();
}
