#include "environments/run/megacrit.hpp"
#include "environments/combat/combat_state.hpp"
#include <algorithm>
#include <stdexcept>

namespace stsrl::run {
namespace {
int room_seed_column(const sts::Map& map, int row, std::string_view rooms, std::uint64_t seed) {
    // Metrics give room symbols, so choose a connected path with the fewest disagreements.
    constexpr int unreachable = 1000;
    auto mismatch = [&](const sts::MapNode& node, int y) {
        return y < static_cast<int>(rooms.size()) && rooms[y] != '-'
            && rooms[y] != node.getRoomSymbol();
    };
    std::array<int, 7> costs;
    for (int x = 0; x < 7; ++x) {
        const auto& node = map.getNode(x, 0);
        costs[x] = node.edgeCount ? int(mismatch(node, 0)) : unreachable;
    }
    for (int y = 0; y < row; ++y) {
        std::array<int, 7> next;
        next.fill(unreachable);
        for (int x = 0; x < 7; ++x) {
            if (costs[x] == unreachable) continue;
            const auto& node = map.getNode(x, y);
            for (int i = 0; i < node.edgeCount; ++i) {
                const int to = node.edges[i];
                int cost = costs[x] + int(mismatch(map.getNode(to, y + 1), y + 1));
                next[to] = std::min(next[to], cost);
            }
        }
        costs = next;
    }
    const int best = *std::ranges::min_element(costs);
    if (best == unreachable) throw std::invalid_argument("Mega Crit start floor is unreachable on seeded map");
    std::vector<int> candidates;
    for (int x = 0; x < 7; ++x)
        if (costs[x] == best) candidates.push_back(x);
    return candidates[seed % candidates.size()];
}
}

sts::GameContext megacrit_position(const nlohmann::json& position) {
    using namespace sts;
    constexpr std::array first_floor{0, 1, 18, 35, 53};
    const auto& start = position.at("start");
    const auto& human = position.at("human");
    const int act = start.at("act"), floor = start.at("floor");
    if (act < 1 || act > 4 || floor < first_floor[act] || start.at("ascension") != 20)
        throw std::invalid_argument("invalid Mega Crit A20 start");
    const auto room = static_cast<Room>(start.at("cur_room").get<int>());
    if (room != Room::MONSTER && room != Room::ELITE && room != Room::BOSS)
        throw std::invalid_argument("Mega Crit start needs a regular battle continuation");
    const auto seed = start.at("seed").get<std::uint64_t>();
    GameContext game{CharacterClass::IRONCLAD, seed, 20};
    for (int i = 2; i <= act; ++i) game.transitionToAct(i);
    game.redKey = human.at("keys").at(0);
    game.greenKey = human.at("keys").at(1);
    game.blueKey = human.at("keys").at(2);
    if (act < 4)
        *game.map = Map::fromSeed(seed, 20, act, human.at("burning_assigned"));
    game.curRoom = room;
    game.lastRoom = static_cast<Room>(start.at("last_room").get<int>());
    game.floorNum = floor;
    game.curEvent = Event::INVALID;
    game.curMapNodeY = room == Room::BOSS && act < 4 ? 15 : floor - first_floor[act];
    if (game.curMapNodeY > 15 || (act == 4 && game.curMapNodeY > 3)
        || (game.curMapNodeY == 15 && room != Room::BOSS))
        throw std::invalid_argument("invalid Mega Crit battle floor");
    const auto path = human.at("room_path").get<std::string>();
    game.curMapNodeX = game.curMapNodeY == 15 ? 0
        : room_seed_column(*game.map, game.curMapNodeY, path, seed);
    const int buff = start.at("burning_elite_buff");
    if (buff >= 0) {
        game.map->burningEliteX = game.curMapNodeX;
        game.map->burningEliteY = game.curMapNodeY;
        game.map->burningEliteBuff = buff;
    } else if (game.map->burningEliteX == game.curMapNodeX && game.map->burningEliteY == game.curMapNodeY) {
        game.map->burningEliteX = -1;
        game.map->burningEliteY = -1;
    }
    game.monsterListOffset = std::min(game.monsterList.size(), int(std::ranges::count(path, 'M')));
    game.eliteMonsterListOffset = std::min(game.eliteMonsterList.size(), int(std::ranges::count(path, 'E')));
    const auto encounter = static_cast<MonsterEncounter>(start.at("encounter").get<int>());
    const auto& bosses = human.at("bosses");
    if (act < 4 && !bosses.empty()) game.boss = static_cast<MonsterEncounter>(bosses.at(0).get<int>());
    if (act == 3 && bosses.size() > 1) game.secondBoss = static_cast<MonsterEncounter>(bosses.at(1).get<int>());
    if (room == Room::BOSS && act < 4) {
        if (act == 3 && floor == 51) {
            game.secondBoss = encounter;
            if (game.boss == encounter)
                game.boss = encounter == MonsterEncounter::TIME_EATER
                    ? MonsterEncounter::AWAKENED_ONE : MonsterEncounter::TIME_EATER;
        } else {
            game.boss = encounter;
            if (act == 3 && game.secondBoss == encounter)
                game.secondBoss = encounter == MonsterEncounter::TIME_EATER
                    ? MonsterEncounter::AWAKENED_ONE : MonsterEncounter::TIME_EATER;
        }
    }
    combat::restore_player(game, start, start.at("deck"));
    const auto remove_owned = [&](auto& pool) { std::erase_if(pool, [&](RelicId id) { return game.hasRelic(id); }); };
    remove_owned(game.commonRelicPool);
    remove_owned(game.uncommonRelicPool);
    remove_owned(game.rareRelicPool);
    remove_owned(game.shopRelicPool);
    remove_owned(game.bossRelicPool);
    game.miscRng = Random(seed + floor);
    game.regainControlAction = [](GameContext& g) { g.afterBattle(); };
    game.enterBattle(encounter);
    return game;
}
}
