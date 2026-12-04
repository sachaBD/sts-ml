#include "environments/run/run.hpp"
#include "environments/run/megacrit.hpp"
#include "agents/combat/search/reward.hpp"
#include "environments/combat/public.hpp"
#include "sim/search/SimpleAgent.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>

namespace stsrl::run {
namespace {
using namespace sts;
using Type = GameAction::RewardsActionType;
bool deck_capacity_exceeded(const std::length_error& error) {
    return std::string_view(error.what()) == "LightSpeed deck capacity exceeded";
}

constexpr std::uint32_t potion_action = 0x80000000U, potion_discard = 0x40000000U;

void execute(GameContext& game, GameAction action) {
    // A potion decision leaves the current screen open.
    if (!action.isPotionAction()) action.execute(game);
    else if (action.isPotionDiscard()) game.discardPotionAtIdx(action.getIdx1());
    else game.drinkPotionAtIdx(action.getIdx1());
}

bool reaches_burning(const Map& map, int x, int y) {
    if (map.burningEliteY < y || y < 0 || y >= int(map.nodes.size())) return false;
    if (y == map.burningEliteY) return x == map.burningEliteX;
    const auto& node = map.getNode(x, y);
    return std::any_of(node.edges.begin(), node.edges.begin() + node.edgeCount,
                       [&](int next) { return reaches_burning(map, next, y + 1); });
}

std::vector<GameAction> legal(const GameContext& game) {
    auto actions = GameAction::getAllActionsInState(game);
    const bool replacing = game.potionCount == game.potionCapacity
        && (game.screenState == ScreenState::REWARDS || game.screenState == ScreenState::SHOP_ROOM)
        && std::ranges::any_of(actions, [](GameAction a) { return a.getRewardsActionType() == Type::POTION; });
    std::erase_if(actions, [&](GameAction action) {
        if (!action.isValidAction(game)) return true;
        if (game.screenState == ScreenState::SHOP_ROOM) {
            if (action.getRewardsActionType() == Type::CARD_REMOVE && game.deck.getTransformableCount() == 0)
                return true;
            return action.getRewardsActionType() == Type::POTION && game.potionCount >= game.potionCapacity;
        }
        if (game.screenState == ScreenState::REST_ROOM)
            return action.getIdx1() == 4 && game.deck.getTransformableCount() == 0;
        return game.screenState == ScreenState::REWARDS && action.getRewardsActionType() == Type::POTION
            && game.potionCount >= game.potionCapacity;
    });
    for (int slot = 0; slot < game.potionCapacity; ++slot) {
        const GameAction drink(potion_action | std::uint32_t(slot));
        const GameAction discard(potion_action | potion_discard | std::uint32_t(slot));
        if (drink.isValidAction(game)) actions.push_back(drink);
        if (replacing && discard.isValidAction(game)) actions.push_back(discard);
    }
    return actions;
}

int route_preference(const GameContext& game, const std::vector<GameAction>& actions) {
    const auto& map = *game.map;
    const int next_y = game.curMapNodeY + 1;
    const bool low_hp = 3 * game.curHp < 2 * game.maxHp;
    const auto weight = [&](const MapNode& node) -> float {
        switch (node.room) {
        case Room::REST: return low_hp ? 10.f : 5.f;
        case Room::SHOP: return game.gold >= 75 ? 5.f : 1.f;
        case Room::EVENT: return 3.f;
        case Room::MONSTER: return game.act == 1 && node.y < 5 ? 5.f : 1.f;
        case Room::ELITE: return low_hp ? -10.f : -2.f;
        case Room::TREASURE: return 4.f;
        default: return 0.f;
        }
    };
    std::array<float, 7> future{};
    for (int y = 14; y >= next_y; --y) {
        std::array<float, 7> current{};
        for (const auto& node : map.nodes[y]) {
            float next = 0.f;
            if (node.edgeCount > 0) {
                next = future[node.edges[0]];
                for (int i = 1; i < node.edgeCount; ++i) next = std::max(next, future[node.edges[i]]);
            }
            current[node.x] = weight(node) + .9f * next;
        }
        future = current;
    }
    int preferred = 0;
    float best = -std::numeric_limits<float>::infinity();
    for (std::size_t i = 0; i < actions.size(); ++i) {
        if (actions[i].isPotionAction()) continue;
        const int x = actions[i].getIdx1();
        float score = future[x];
        if (game.act == 3 && !game.greenKey && reaches_burning(map, x, next_y))
            score += 100.f;
        if (score > best) {
            preferred = int(i);
            best = score;
        }
    }
    return preferred;
}

int preference(const GameContext& game, const std::vector<GameAction>& actions, bool route_prior) try {
    if (route_prior && game.act < 4 && game.screenState == ScreenState::MAP_SCREEN && game.curMapNodeY < 14)
        return route_preference(game, actions);
    // The bootstrap policy must be able to reach Act 4 on its own prefixes.
    if (!game.greenKey && game.screenState == ScreenState::MAP_SCREEN && game.curMapNodeY < 14) {
        for (std::size_t i = 0; i < actions.size(); ++i)
            if (reaches_burning(*game.map, actions[i].getIdx1(), game.curMapNodeY + 1))
                return int(i);
    }
    for (std::size_t i = 0; i < actions.size(); ++i) {
        const auto a = actions[i];
        if (!game.blueKey && game.screenState == ScreenState::REWARDS
            && game.info.rewardsContainer.sapphireKey && a.getRewardsActionType() == Type::KEY)
            return int(i);
        if (!game.redKey && game.screenState == ScreenState::REST_ROOM && game.act == 3
            && game.curMapNodeY == 14 && a.getIdx1() == 2)
            return int(i);
        if (game.screenState == ScreenState::REWARDS && a.getRewardsActionType() == Type::GOLD)
            return int(i);
    }
    auto copy = game;
    if (game.map) copy.map = std::make_shared<Map>(*game.map);
    sts::search::SimpleAgent agent;
    agent.curGameContext = &copy;
    agent.stepOutOfCombat(copy);
    if (!agent.actionHistory.empty()) {
        const auto bits = std::uint32_t(agent.actionHistory.front());
        for (std::size_t i = 0; i < actions.size(); ++i)
            if (actions[i].bits == bits) return int(i);
    }
    return 0;
} catch (const std::length_error& error) {
    if (!deck_capacity_exceeded(error)) throw;
    const auto skip = std::ranges::find_if(actions, [](GameAction a) {
        return !a.isPotionAction() && a.getRewardsActionType() == Type::SKIP;
    });
    return skip == actions.end() ? 0 : int(skip - actions.begin());
}

std::vector<float> state_features(const GameContext& g) {
    std::vector<float> x{g.curHp / 100.f, g.maxHp / 100.f, g.gold / 500.f, g.act / 4.f,
                         g.floorNum / 60.f, (g.curMapNodeX + 1) / 7.f, (g.curMapNodeY + 1) / 15.f,
                         g.redKey ? 1.f : 0.f, g.greenKey ? 1.f : 0.f, g.blueKey ? 1.f : 0.f,
                         g.potionCapacity / 5.f, g.cardRarityFactor / 100.f, g.potionChance / 100.f,
                         static_cast<int>(g.boss) / 64.f, static_cast<int>(g.curEvent) / 100.f,
                         static_cast<int>(g.screenState) / 10.f, static_cast<int>(g.curRoom) / 10.f,
                         static_cast<int>(g.info.selectScreenType) / 10.f};
    const auto deck = x.size();
    x.resize(deck + 2 * std::size(cardEnumStrings));
    for (const auto& c : g.deck.cards) {
        const auto id = static_cast<std::size_t>(c.id);
        if (id < std::size(cardEnumStrings)) {
            x[deck + 2 * id] += .25f;
            x[deck + 2 * id + 1] += .25f * c.getUpgraded();
        }
    }
    const auto relics = x.size();
    x.resize(relics + 2 * std::size(relicEnumNames));
    for (const auto& r : g.relics.relics) {
        const auto id = static_cast<std::size_t>(r.id);
        if (id < std::size(relicEnumNames)) {
            x[relics + 2 * id] = 1.f;
            x[relics + 2 * id + 1] = r.data / 10.f;
        }
    }
    const auto potions = x.size();
    x.resize(potions + std::size(potionEnumNames));
    for (int i = 0; i < g.potionCapacity; ++i) {
        const auto id = static_cast<std::size_t>(g.potions[i]);
        if (id < std::size(potionEnumNames)) x[potions + id] += .25f;
    }
    const auto map = x.size();
    constexpr std::size_t rooms = std::size(roomStrings), node_width = rooms + 7 + 1;
    x.resize(map + 15 * 7 * node_width);
    if (g.map)
        for (const auto& row : g.map->nodes)
            for (const auto& node : row) {
                const auto start = map + (node.y * 7 + node.x) * node_width;
                x[start + static_cast<int>(node.room)] = 1.f;
                for (int i = 0; i < node.edgeCount; ++i) x[start + rooms + node.edges[i]] = 1.f;
                x[start + rooms + 7] = node.x == g.map->burningEliteX && node.y == g.map->burningEliteY;
            }
    return x;
}

std::array<float, 6> action_features(const GameContext& g, GameAction a) {
    using S = ScreenState;
    int category = static_cast<int>(g.screenState) * 8;
    int item = 0, upgrade = 0, price = 0;
    const int i = a.getIdx1(), j = a.getIdx2();
    const auto card = [&](const Card& c) { item = 1 + static_cast<int>(c.id); upgrade = c.getUpgraded(); };
    const auto relic = [&](RelicId r) { item = 1 + std::size(cardEnumStrings) + static_cast<int>(r); };
    const auto potion = [&](Potion p) {
        item = 1 + std::size(cardEnumStrings) + std::size(relicEnumNames) + static_cast<int>(p);
    };
    if (a.isPotionAction()) {
        category = a.isPotionDiscard() ? 89 : 88;
        potion(g.potions[i]);
    } else if (g.screenState == S::EVENT_SCREEN && g.curEvent == Event::NEOW) {
        item = 1 + std::size(cardEnumStrings) + std::size(relicEnumNames) + std::size(potionEnumNames)
            + static_cast<int>(g.info.neowRewards[i].r);
        upgrade = static_cast<int>(g.info.neowRewards[i].d);
    } else if (g.screenState == S::REWARDS) {
        const auto type = a.getRewardsActionType();
        category += static_cast<int>(type);
        const auto& reward = g.info.rewardsContainer;
        if (type == Type::CARD && j != 5) card(reward.cardRewards[i][j]);
        if (type == Type::RELIC) relic(reward.relics[i]);
        if (type == Type::POTION) potion(reward.potions[i]);
        if (type == Type::GOLD) price = reward.gold[i];
    } else if (g.screenState == S::SHOP_ROOM) {
        const auto type = a.getRewardsActionType();
        category += static_cast<int>(type);
        const auto& shop = g.info.shop;
        if (type == Type::CARD) { card(shop.cards[i]); price = shop.cardPrice(i); }
        if (type == Type::RELIC) { relic(shop.relics[i]); price = shop.relicPrice(i); }
        if (type == Type::POTION) { potion(shop.potions[i]); price = shop.potionPrice(i); }
        if (type == Type::CARD_REMOVE) price = shop.removeCost;
    } else if (g.screenState == S::BOSS_RELIC_REWARDS && i < 3) {
        relic(g.info.bossRelics[i]);
    } else if (g.screenState == S::CARD_SELECT) {
        card(g.info.toSelectCards[i].card);
    } else if (g.screenState == S::MAP_SCREEN && g.curMapNodeY < 14) {
        const auto next = g.curMapNodeY + 1;
        category += std::min(7, static_cast<int>(g.map->getNode(i, next).room));
        upgrade = reaches_burning(*g.map, i, next);
    }
    return {float(category), float(item), i / 16.f, j / 16.f, upgrade / 4.f, price / 300.f};
}

constexpr search::CombatReward combat_reward{.win_bonus = 4, .hp_weight = 1, .boss_hp_divisor = 4};
}

Run::Run(std::uint64_t seed) : state_{sts::CharacterClass::IRONCLAD, seed, 20} { advance(); }
Run::Run(const nlohmann::json& position)
    : state_{megacrit_position(position)}, cleared_act_{state_.act - 1} { advance(); }

bool Run::ended() const { return capped_ || state_.outcome != sts::GameOutcome::UNDECIDED; }
bool Run::won() const { return state_.act == 4 && state_.outcome == sts::GameOutcome::PLAYER_VICTORY; }

std::size_t Run::choices() const { return fight_ ? moves_.size() : options_.size(); }

void Run::restore(std::span<const std::uint32_t> prefix) {
    if (!prefix_.empty()) throw std::invalid_argument("restore requires a fresh run");
    for (const auto bits : prefix) {
        std::size_t choice = 0;
        for (; choice < choices(); ++choice)
            if ((fight_ ? moves_[choice].bits : options_[choice].bits) == bits) break;
        if (choice == choices()) throw std::invalid_argument("snapshot contains an illegal decision");
        step(choice);
        while (take_combat_end()) {}
    }
}

void Run::step(std::size_t choice) try {
    if (ended() || choice >= choices()) throw std::invalid_argument("run choice is out of range");
    if (fight_) {
        const auto action = moves_[choice];
        prefix_.push_back(action.bits);
        decisions_.push_back(player::vitals(fight_->state()));
        fight_->play(action);
    } else {
        const auto action = options_[choice];
        prefix_.push_back(action.bits);
        execute_macro(action);
    }
    advance();
} catch (const std::length_error& error) {
    if (!deck_capacity_exceeded(error)) throw;
    capped_ = true;
}

void Run::record_floor_transition(int old_floor, int boundary_hp) {
    if (old_floor != state_.floorNum) floor_ends_.push_back({old_floor, boundary_hp});
    if (ended() && !capped_) floor_ends_.push_back({state_.floorNum, died() ? 0 : state_.curHp});
}

void Run::execute_macro(GameAction action) {
    const int floor = state_.floorNum, hp = state_.curHp;
    execute(state_, action);
    ++macro_steps_;
    record_floor_transition(floor, hp);
}

void Run::advance() try {
    options_.clear();
    moves_.clear();
    while (!ended()) {
        if (macro_steps_ >= 1024) {
            capped_ = true;
            return;
        }
        if (state_.screenState == sts::ScreenState::BATTLE) {
            if (!fight_) {
                sts::BattleContext battle;
                battle.init(state_);
                fight_.emplace(battle, state_.seed);
            }
            if (!fight_->over()) {
                moves_ = combat::legal_actions(fight_->state());
                if (moves_.empty()) throw std::runtime_error("combat has no legal actions");
                return;
            }
            auto& end = fight_->state();
            const bool cleared = end.outcome == sts::Outcome::PLAYER_VICTORY && !end.escapedCombat
                && state_.curRoom == sts::Room::BOSS && state_.act <= 3
                && (state_.act != 3 || state_.ascension < 20 || end.encounter != state_.boss);
            if (cleared) cleared_act_ = state_.act;
            const auto reward = end.escapedCombat ? 0. : combat_reward.terminal(end) / combat_reward.win_bonus;
            combat_end_ = CombatEnd{reward, {}};
            for (const auto& row : decisions_) {
                auto target = player::targets(row, fight_->turn_starts(), end);
                if (end.escapedCombat) target[nn::layout::sample::targets::won] = 0.f;
                combat_end_->targets.push_back(target);
            }
            decisions_.clear();
            if (end.outcome == sts::Outcome::UNDECIDED) capped_ = true;
            else {
                const int floor = state_.floorNum, act = state_.act;
                end.exitBattle(state_);
                if (cleared && act == 3) act3_clear_floor_ = floor;
                // An inline boss handoff also applies next-room effects (including the Act 4 heal).
                record_floor_transition(floor, end.player.curHp);
            }
            fight_.reset();
            // A new combat may be triggered immediately by exitBattle. Yield to publish this one's targets first.
            return;
        }
        observe_relics();
        options_ = legal(state_);
        if (options_.empty()) throw std::runtime_error("no legal options on overworld screen "
                                                        + std::to_string(static_cast<int>(state_.screenState)));
        if (options_.size() > 1) return;
        execute_macro(options_.front());
        options_.clear();
    }
} catch (const std::length_error& error) {
    if (!deck_capacity_exceeded(error)) throw;
    capped_ = true;
}

std::optional<CombatEnd> Run::take_combat_end() {
    auto finished = std::exchange(combat_end_, std::nullopt);
    if (finished) advance();
    return finished;
}

Options Run::options(bool route_prior, bool deck_tokens) const {
    if (ended() || fight_ || options_.empty()) throw std::logic_error("no strategic choice available");
    Options out{state_features(state_), {}, preference(state_, options_, route_prior), {}};
    if (deck_tokens) {
        const auto& deck = state_.deck;
        out.deck.reserve(deck.cards.size());
        for (int i = 0; i < std::ssize(deck.cards); ++i) {
            const auto& card = deck.cards[i];
            const bool bottled = std::ranges::find(deck.bottleIdxs, i) != deck.bottleIdxs.end();
            out.deck.push_back({0.f, 1.f + static_cast<float>(card.id), card.getUpgraded() / 4.f,
                                card.misc / 50.f, bottled ? 1.f : 0.f, 0.f});
        }
    }
    for (const auto action : options_) out.actions.push_back(action_features(state_, action));
    return out;
}

infra::Tokens Run::combat_tokens(nn::Encoding encoding) const {
    if (!fight_ || moves_.empty()) throw std::logic_error("no combat choice available");
    return nn::encode(fight_->state(), moves_, encoding);
}
}
