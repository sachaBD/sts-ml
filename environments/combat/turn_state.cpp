#include "environments/combat/turn_state.hpp"
#include "constants/Cards.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include <algorithm>
#include <array>
#include <iterator>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;
namespace S = sts;
using PS = ::PlayerStatus;
using MS = S::MonsterStatus;

constexpr int player_statuses = static_cast<int>(PS::THE_BOMB);  // the bomb keeps its own counters
constexpr int monster_statuses = static_cast<int>(MS::INVALID);
constexpr int max_pile = S::CardManager::MAX_GROUP_SIZE;

template <std::size_t... I>
constexpr auto player_flag_setters(std::index_sequence<I...>) {
    return std::array<void (*)(S::Player&, bool), sizeof...(I)>{
        [](S::Player& p, bool on) { p.setHasStatus<static_cast<PS>(I)>(on); }...};
}
constexpr auto set_player_flag = player_flag_setters(std::make_index_sequence<player_statuses>{});

template <std::size_t... I>
constexpr auto monster_status_setters(std::index_sequence<I...>) {
    return std::array<void (*)(S::Monster&, int), sizeof...(I)>{[](S::Monster& m, int amount) {
        constexpr auto s = static_cast<MS>(I);
        m.setStatus<s>(amount);
        if constexpr (s != MS::STRENGTH) m.setHasStatus<s>(amount != 0);
    }...};
}
constexpr auto set_monster_status = monster_status_setters(std::make_index_sequence<monster_statuses>{});

bool core(PS s) { return s == PS::ARTIFACT || s == PS::DEXTERITY || s == PS::STRENGTH || s == PS::FOCUS; }
// Statuses the player holds as a flag, without an amount.
bool flag_only(PS s) {
    return s == PS::BARRICADE || s == PS::CORRUPTION || s == PS::CONFUSED || s == PS::PEN_NIB || s == PS::SURROUNDED;
}
int& core_field(S::Player& p, PS s) {
    return s == PS::ARTIFACT ? p.artifact : s == PS::DEXTERITY ? p.dexterity : s == PS::FOCUS ? p.focus : p.strength;
}

template <std::size_t N>
int named(const char* const (&names)[N], const std::string& name, int first, int last, const char* what) {
    for (int i = first; i < last; ++i)
        if (name == names[i]) return i;
    throw std::invalid_argument{std::string{"unknown "} + what + ": " + name};
}

int bounded(const Json& j, const char* key, int lo, int hi) {
    const int v = j.at(key).get<int>();
    if (v < lo || v > hi)
        throw std::invalid_argument{std::string{key} + " must be in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]"};
    return v;
}

Json card_json(const S::CardInstance& c) {
    return {{"id", static_cast<int>(c.getId())}, {"upgraded", c.getUpgradeCount() > 0}};
}

Json player_json(const S::Player& p) {
    Json statuses = Json::object();
    for (int i = 1; i < player_statuses; ++i) {
        const auto s = static_cast<PS>(i);
        if (!p.hasStatusRuntime(s)) continue;
        const int amount = core(s) || p.statusMap.count(s) ? p.getStatusRuntime(s) : 1;
        if (amount != 0) statuses[playerStatusEnumStrings[i]] = amount;
    }
    return {{"hp", p.curHp}, {"max_hp", p.maxHp}, {"block", p.block}, {"energy", p.energy}, {"statuses", statuses}};
}

Json monster_json(const S::Monster& m) {
    Json statuses = Json::object();
    for (int i = 0; i < monster_statuses; ++i) {
        const auto s = static_cast<MS>(i);
        const int amount = S::isBooleanPower(s) ? m.hasStatusInternal(s) : m.getStatusInternal(s);
        if (amount != 0) statuses[S::monsterStatusEnumStrings[i]] = amount;
    }
    return {{"hp", m.curHp}, {"max_hp", m.maxHp}, {"block", m.block},
            {"intent", S::monsterMoveStrings[static_cast<int>(m.moveHistory[0])]}, {"statuses", statuses}};
}

void set_player(S::Player& p, const Json& j) {
    p.maxHp = bounded(j, "max_hp", 1, 9999);
    p.curHp = bounded(j, "hp", 1, p.maxHp);
    p.block = bounded(j, "block", 0, 999);
    p.energy = bounded(j, "energy", 0, 999);
    for (int i = 1; i < player_statuses; ++i) {
        const auto s = static_cast<PS>(i);
        if (core(s)) core_field(p, s) = 0;
        else set_player_flag[i](p, false);
    }
    p.statusMap.clear();
    for (const auto& [name, value] : j.at("statuses").items()) {
        const auto s = static_cast<PS>(named(playerStatusEnumStrings, name, 1, player_statuses, "player status"));
        const int amount = value.get<int>();
        if (amount == 0) continue;
        if (core(s)) {
            core_field(p, s) = amount;
            continue;
        }
        set_player_flag[static_cast<int>(s)](p, true);
        if (!flag_only(s)) p.statusMap[s] = static_cast<std::int16_t>(amount);
    }
}

void set_monster(S::Monster& m, const Json& j) {
    m.maxHp = bounded(j, "max_hp", 1, 9999);
    m.curHp = bounded(j, "hp", 1, m.maxHp);
    m.block = bounded(j, "block", 0, 999);
    const auto intent = j.at("intent").get<std::string>();
    const auto moves = monster_moves(m);
    if (intent != S::monsterMoveStrings[static_cast<int>(m.moveHistory[0])] && std::ranges::find(moves, Json(intent)) == moves.end())
        throw std::invalid_argument{"not a move of " + std::string{S::monsterIdStrings[static_cast<int>(m.id)]} + ": " + intent};
    m.moveHistory[0] = static_cast<S::MMID>(named(S::monsterMoveStrings, intent, 0, static_cast<int>(std::size(S::monsterMoveStrings)), "move"));
    for (int i = 0; i < monster_statuses; ++i) set_monster_status[i](m, 0);
    int unique0 = 0, unique1 = 0;
    for (const auto& [name, value] : j.at("statuses").items()) {
        const int s = named(S::monsterStatusEnumStrings, name, 0, monster_statuses, "monster status");
        const int amount = value.get<int>();
        if (amount == 0) continue;
        unique0 += s >= static_cast<int>(MS::ANGRY) && s <= static_cast<int>(MS::TIME_WARP);
        unique1 += s >= static_cast<int>(MS::INVINCIBLE) && s <= static_cast<int>(MS::SHARP_HIDE);
        set_monster_status[s](m, amount);
    }
    if (unique0 > 1 || unique1 > 1)
        throw std::invalid_argument{"a monster holds at most one of Angry … Time Warp and one of Invincible, Reactive, Sharp Hide"};
}

// The battle's card instances, reused for cards the turn keeps so their unique ids and counters stay.
class CardPool {
public:
    explicit CardPool(S::CardManager& cards) : cards_{cards} {
        pool_.assign(cards.hand.begin(), cards.hand.begin() + cards.cardsInHand);
        pool_.insert(pool_.end(), cards.drawPile.begin(), cards.drawPile.end());
        pool_.insert(pool_.end(), cards.discardPile.begin(), cards.discardPile.end());
        pool_.insert(pool_.end(), cards.exhaustPile.begin(), cards.exhaustPile.end());
    }

    S::CardInstance take(const Json& j) {
        const int id = j.at("id").get<int>();
        if (id <= 0 || id >= static_cast<int>(std::size(S::cardEnumStrings)))
            throw std::invalid_argument{"unknown card id " + std::to_string(id)};
        const bool upgraded = j.at("upgraded").get<bool>();
        for (auto it = pool_.begin(); it != pool_.end(); ++it) {
            if (static_cast<int>(it->getId()) == id && (it->getUpgradeCount() > 0) == upgraded) {
                const auto c = *it;
                pool_.erase(it);
                return c;
            }
        }
        S::CardInstance c{static_cast<S::CardId>(id), upgraded};
        c.uniqueId = static_cast<std::int16_t>(cards_.nextUniqueCardId++);
        return c;
    }

private:
    S::CardManager& cards_;
    std::vector<S::CardInstance> pool_;
};

void set_cards(S::CardManager& cards, const Json& turn) {
    const auto& hand = turn.at("hand");
    const auto& draw = turn.at("draw");
    const auto& discard = turn.at("discard");
    const auto& exhaust = turn.at("exhaust");
    if (hand.size() > S::CardManager::MAX_HAND_SIZE)
        throw std::invalid_argument{"at most " + std::to_string(S::CardManager::MAX_HAND_SIZE) + " cards in hand"};
    if (draw.size() > max_pile || discard.size() > max_pile || exhaust.size() > max_pile)
        throw std::invalid_argument{"at most " + std::to_string(max_pile) + " cards in a pile"};
    CardPool pool{cards};
    cards.cardsInHand = 0;
    cards.drawPile.clear();
    cards.discardPile.clear();
    cards.exhaustPile.clear();
    cards.handNormalityCount = cards.handPainCount = cards.strikeCount = 0;
    cards.handBloodCardCount = cards.drawPileBloodCardCount = cards.discardPileBloodCardCount = 0;
    for (const auto& j : hand) {
        const auto c = pool.take(j);
        cards.notifyAddCardToCombat(c);
        cards.moveToHand(c);
    }
    for (auto it = draw.rbegin(); it != draw.rend(); ++it) {  // the pile's back is its top
        const auto c = pool.take(*it);
        cards.notifyAddCardToCombat(c);
        cards.insertToDrawPile(static_cast<int>(cards.drawPile.size()), c);
    }
    for (const auto& j : discard) {
        const auto c = pool.take(j);
        cards.notifyAddCardToCombat(c);
        cards.moveToDiscardPile(c);
    }
    for (const auto& j : exhaust) cards.exhaustPile.push_back(pool.take(j));
}
}  // namespace

Json turn_json(const S::BattleContext& bc) {
    const auto& cards = bc.cards;
    Json hand = Json::array(), draw = Json::array(), discard = Json::array(), exhaust = Json::array();
    for (int i = 0; i < cards.cardsInHand; ++i) hand.push_back(card_json(cards.hand[i]));
    for (auto it = cards.drawPile.rbegin(); it != cards.drawPile.rend(); ++it) draw.push_back(card_json(*it));
    for (const auto& c : cards.discardPile) discard.push_back(card_json(c));
    for (const auto& c : cards.exhaustPile) exhaust.push_back(card_json(c));
    Json monsters = Json::array();
    for (int i = 0; i < bc.monsters.monsterCount; ++i) monsters.push_back(monster_json(bc.monsters.arr[i]));
    return {{"turn", bc.turn}, {"player", player_json(bc.player)}, {"hand", hand}, {"draw", draw},
            {"discard", discard}, {"exhaust", exhaust}, {"monsters", monsters}};
}

void set_turn(S::BattleContext& bc, const Json& turn) {
    auto next = bc;
    try {
        next.turn = bounded(turn, "turn", 0, 999);
        set_player(next.player, turn.at("player"));
        set_cards(next.cards, turn);
        const auto& monsters = turn.at("monsters");
        if (static_cast<int>(monsters.size()) != next.monsters.monsterCount)
            throw std::invalid_argument{"the encounter has " + std::to_string(next.monsters.monsterCount) + " monsters"};
        for (int i = 0; i < next.monsters.monsterCount; ++i)
            if (next.monsters.arr[i].isAlive()) set_monster(next.monsters.arr[i], monsters[i]);
    } catch (const Json::exception& e) {
        throw std::invalid_argument{e.what()};
    }
    bc = next;
}

Json monster_moves(const S::Monster& m) {
    const std::string prefix = std::string{S::monsterIdStrings[static_cast<int>(m.id)]} + "_";
    Json moves = Json::array();
    for (const char* move : S::monsterMoveStrings)
        if (std::string{move}.starts_with(prefix)) moves.push_back(move);
    return moves;
}
}  // namespace stsrl::combat
