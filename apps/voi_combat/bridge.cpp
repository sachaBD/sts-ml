// JSON-lines adapter: Python owns the search tree; the bridge owns combat states.
#include "apps/voi_combat/session.hpp"
#include "agents/combat/nn/network.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <stdexcept>

using namespace stsrl;
using Json = nlohmann::json;

int main(int argc, char** argv) try {
    bool gpu = false, trace = false;
    if (argc < 2) throw std::invalid_argument{"usage: voi_combat_bridge MODEL_DIR [--gpu] [--trace]"};
    for (int i = 2; i < argc; ++i) {
        const std::string_view flag{argv[i]};
        if (flag == "--gpu") gpu = true;
        else if (flag == "--trace") trace = true;
        else throw std::invalid_argument{"unknown bridge option"};
    }
    auto net = nn::load_network(argv[1], gpu ? nn::Backends::all : nn::Backends::cpu);
    auto predict = [&net](const infra::Tokens& tokens) {
        const auto backend = std::ranges::find_if(net.backends, [&](const auto& b){ return b->accepts(tokens); });
        if (backend == net.backends.end()) throw std::logic_error{"no backend accepts input"};
        std::vector<std::uint16_t> packed;
        (*backend)->prepare(tokens, packed);
        const std::array batch{infra::Input{&tokens, packed}};
        return std::pair{(*backend)->evaluate(batch).at(0), backend->get() != net.backends.back().get()};
    };
    for (std::string line; std::getline(std::cin, line);) {
        voi_combat::Session session{Json::parse(line), net.encoding, predict, trace};
        auto result = session.root();
        std::cout << result.dump() << std::endl;
        while (!result.contains("win")) {
            if (!std::getline(std::cin, line)) throw std::runtime_error{"unexpected end of decision"};
            result = session.run(Json::parse(line));
            std::cout << result.dump() << std::endl;
        }
    }
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
