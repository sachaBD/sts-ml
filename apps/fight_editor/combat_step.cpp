// A fight played from its start: one JSON request per stdin line, {"start", "moves": [action bits, ...]}, answered
// on one stdout line with {"view", "history": [{"bits", "desc", "turn"}, ...], "over"} or {"error"}.
// Forced moves are played as player::Fight plays them and are not part of "moves".
#include "agents/combat/player/decision.hpp"
#include "environments/combat/fight_start.hpp"
#include "environments/combat/public.hpp"
#include "environments/combat/view.hpp"
#include <algorithm>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>

namespace {
using Json = nlohmann::json;
using namespace stsrl;

Json step(const Json& request) {
    const auto& start = request.at("start");
    player::Fight fight{combat::start_battle(start), start.at("seed").get<std::uint64_t>()};
    Json history = Json::array();
    for (const auto& bits : request.at("moves")) {
        if (!bits.is_number_unsigned() || bits > std::numeric_limits<std::uint32_t>::max())
            throw std::invalid_argument{"action bits must be unsigned 32-bit integers"};
        if (fight.over()) throw std::invalid_argument{"move after the fight ended"};
        const search::Action action{bits.get<std::uint32_t>()};
        const auto legal = combat::legal_actions(fight.state());
        if (std::ranges::find(legal, action) == legal.end()) throw std::invalid_argument{"illegal move " + bits.dump()};
        std::ostringstream desc;
        action.printDesc(desc, fight.state());
        history.push_back({{"bits", action.bits}, {"desc", desc.str()}, {"turn", fight.state().turn}});
        fight.play(action);
    }
    return {{"view", combat::view(fight.state())}, {"history", history}, {"over", fight.over()}};
}
}  // namespace

int main() {
    std::string line;
    while (std::getline(std::cin, line)) {
        Json reply;
        try {
            reply = step(Json::parse(line));
        } catch (const std::exception& e) {
            reply = {{"error", e.what()}};
        }
        std::cout << reply.dump() << std::endl;
    }
}
