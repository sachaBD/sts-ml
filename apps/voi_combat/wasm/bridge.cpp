#include "apps/voi_combat/session.hpp"
#include "infra/inference/web/predict.hpp"
#include <emscripten.h>
#include <stdexcept>

extern "C" EMSCRIPTEN_KEEPALIVE const char* voi_json(const char* input) {
    using namespace stsrl;
    using Json = nlohmann::json;
    static std::string response;
    static std::unique_ptr<voi_combat::Session> session;
    try {
        const auto command = Json::parse(input);
        if (command.contains("start_json")) {
            const auto start = Json::parse(command.at("start_json").get<std::string>());
            auto next = std::make_unique<voi_combat::Session>(start,
                nn::encoding_from_name(command.at("encoding").get<std::string>()), [](const infra::Tokens& tokens) {
                    auto result = infra::web_predict({&tokens, 1}, nn::width);
                    return std::pair{std::move(result.front()), false};
                }, true);
            response = next->root().dump();
            session = std::move(next);
        } else if (command.contains("close")) {
            session.reset();
            response = "{}";
        } else {
            if (!session) throw std::logic_error{"no open fight"};
            response = (command.contains("root") ? session->root() : session->run(command)).dump();
        }
    } catch (const std::exception& error) {
        response = Json{{"error", error.what()}}.dump();
    }
    return response.c_str();
}
