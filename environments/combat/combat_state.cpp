#include "environments/combat/combat_state.hpp"
#include "constants/Cards.h"
#include "constants/CharacterClasses.h"
#include "constants/MonsterIds.h"
#include "constants/MonsterMoves.h"
#include "constants/MonsterStatusEffects.h"
#include "constants/PlayerStatusEffects.h"
#include "constants/Rooms.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace stsrl::combat {
namespace {
using Json = nlohmann::json;
namespace S = sts;
using PS = ::PlayerStatus;
using MS = S::MonsterStatus;

constexpr int player_statuses = static_cast<int>(PS::THE_BOMB);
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

void restore_rng(S::Random& r, const Json& j) {
    r.counter = j.at("counter").get<std::int32_t>();
    r.seed0 = j.at("seed0").get<std::uint64_t>();
    r.seed1 = j.at("seed1").get<std::uint64_t>();
}

S::GameContext build_game(const Json& s) {
    S::GameContext gc{S::CharacterClass::IRONCLAD, s.at("seed").get<std::uint64_t>(), s.at("ascension").get<int>()};
    gc.act = s.at("act");
    gc.floorNum = s.at("floor");
    gc.info.encounter = static_cast<S::MonsterEncounter>(s.at("encounter").get<int>());
    gc.curRoom = static_cast<S::Room>(s.at("cur_room").get<int>());
    gc.lastRoom = static_cast<S::Room>(s.at("last_room").get<int>());
    if (const int buff = s.at("burning_elite_buff"); buff >= 0) {
        gc.curMapNodeX = gc.map->burningEliteX;
        gc.curMapNodeY = gc.map->burningEliteY;
        gc.map->burningEliteBuff = buff;
    } else {
        gc.curMapNodeX = -7;
        gc.curMapNodeY = -7;
    }
    restore_player(gc, s, s.at("draw"));
    restore_rng(gc.miscRng, s.at("misc_rng"));
    restore_rng(gc.potionRng, s.at("potion_rng"));
    gc.screenState = S::ScreenState::BATTLE;
    return gc;
}

Json card_json(const S::CardInstance& c) {
    return {{"id", static_cast<int>(c.getId())}, {"upgraded", c.getUpgradeCount() > 0}, {"misc", c.specialData}};
}

Json player_statuses_json(const S::Player& p) {
    Json statuses = Json::object();
    for (int i = 1; i < player_statuses; ++i) {
        const auto s = static_cast<PS>(i);
        if (!p.hasStatusRuntime(s)) continue;
        const int amount = core(s) || p.statusMap.count(s) ? p.getStatusRuntime(s) : 1;
        if (amount != 0) statuses[playerStatusEnumStrings[i]] = amount;
    }
    return statuses;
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

void apply_player(S::Player& p, const Json& j) {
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

void apply_monster(S::Monster& m, const Json& j) {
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
        const auto misc = static_cast<std::int16_t>(j.value("misc", 0));
        for (auto it = pool_.begin(); it != pool_.end(); ++it) {
            if (static_cast<int>(it->getId()) == id && (it->getUpgradeCount() > 0) == upgraded && it->specialData == misc) {
                const auto c = *it;
                pool_.erase(it);
                return c;
            }
        }
        S::CardInstance c{static_cast<S::CardId>(id), upgraded};
        c.specialData = misc;
        c.uniqueId = static_cast<std::int16_t>(cards_.nextUniqueCardId++);
        return c;
    }

private:
    S::CardManager& cards_;
    std::vector<S::CardInstance> pool_;
};

void apply_cards(S::CardManager& cards, const Json& s) {
    const auto& hand = s.at("hand");
    const auto& draw = s.at("draw");
    const auto& discard = s.at("discard");
    const auto& exhaust = s.at("exhaust");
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
    for (auto it = draw.rbegin(); it != draw.rend(); ++it) {  // drawPile's back is its top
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

void restore_player(S::GameContext& gc, const Json& s, const Json& deck) {
    gc.curHp = s.at("hp");
    gc.maxHp = s.at("max_hp");
    gc.gold = s.at("gold");
    gc.potionCapacity = s.at("potion_capacity");
    std::fill(gc.potions.begin(), gc.potions.end(), S::Potion::EMPTY_POTION_SLOT);
    gc.potionCount = 0;
    const auto& potions = s.at("potions");
    if (static_cast<int>(potions.size()) != gc.potionCapacity) throw std::invalid_argument{"combat state: potion slots"};
    for (std::size_t i = 0; i < potions.size(); ++i) {
        gc.potions[i] = static_cast<S::Potion>(potions[i].get<int>());
        if (gc.potions[i] != S::Potion::EMPTY_POTION_SLOT) ++gc.potionCount;
    }
    gc.relics = S::RelicContainer{};
    for (const auto& r : s.at("relics"))
        gc.relics.add({static_cast<S::RelicId>(r.at("id").get<int>()), r.at("data").get<int>()});
    gc.deck = S::Deck{};
    for (const auto& c : deck) {
        S::Card card{static_cast<S::CardId>(c.at("id").get<int>())};
        card.upgraded = c.at("upgraded").get<bool>();
        card.misc = static_cast<std::int16_t>(c.value("misc", 0));
        gc.deck.obtainRaw(card);
    }
    const auto& bottled = s.at("bottled");
    if (bottled.size() != 3) throw std::invalid_argument{"combat state: bottled"};
    for (int i = 0; i < 3; ++i) gc.deck.bottleIdxs[i] = bottled[i].get<int>();
}

S::BattleContext load_battle(const Json& state) {
    try {
        const bool turn_set = state.contains("turn") && !state.at("turn").is_null();
        const bool monsters_set = state.contains("monsters") && !state.at("monsters").is_null();
        if (turn_set != monsters_set)
            throw std::invalid_argument{"turn and monsters must both be null (pre-combat) or both set (live turn)"};
        auto gc = build_game(state);
        if (turn_set) gc.deck.bottleIdxs = {-1, -1, -1};
        S::BattleContext bc;
        bc.init(gc);
        if (!turn_set) return bc;

        bc.turn = bounded(state, "turn", 0, 999);
        apply_player(bc.player, state);
        apply_cards(bc.cards, state);
        const auto& monsters = state.at("monsters");
        if (static_cast<int>(monsters.size()) != bc.monsters.monsterCount)
            throw std::invalid_argument{"the encounter has " + std::to_string(bc.monsters.monsterCount) + " monsters"};
        for (int i = 0; i < bc.monsters.monsterCount; ++i)
            if (bc.monsters.arr[i].isAlive()) apply_monster(bc.monsters.arr[i], monsters[i]);
        return bc;
    } catch (const Json::exception& e) {
        throw std::invalid_argument{e.what()};
    }
}

Json state_json(const S::BattleContext& bc, const Json& base) {
    Json out = base;
    out["turn"] = bc.turn;
    out["hp"] = bc.player.curHp;
    out["max_hp"] = bc.player.maxHp;
    out["block"] = bc.player.block;
    out["energy"] = bc.player.energy;
    out["statuses"] = player_statuses_json(bc.player);

    const auto& c = bc.cards;
    Json hand = Json::array(), draw = Json::array(), discard = Json::array(), exhaust = Json::array();
    for (int i = 0; i < c.cardsInHand; ++i) hand.push_back(card_json(c.hand[i]));
    for (auto it = c.drawPile.rbegin(); it != c.drawPile.rend(); ++it) draw.push_back(card_json(*it));
    for (const auto& card : c.discardPile) discard.push_back(card_json(card));
    for (const auto& card : c.exhaustPile) exhaust.push_back(card_json(card));
    out["hand"] = std::move(hand);
    out["draw"] = std::move(draw);
    out["discard"] = std::move(discard);
    out["exhaust"] = std::move(exhaust);

    Json monsters = Json::array();
    for (int i = 0; i < bc.monsters.monsterCount; ++i) monsters.push_back(monster_json(bc.monsters.arr[i]));
    out["monsters"] = std::move(monsters);
    return out;
}

Json monster_moves(const S::Monster& m) {
    const std::string prefix = std::string{S::monsterIdStrings[static_cast<int>(m.id)]} + "_";
    Json moves = Json::array();
    for (const char* move : S::monsterMoveStrings)
        if (std::string{move}.starts_with(prefix)) moves.push_back(move);
    return moves;
}
}  // namespace stsrl::combat
