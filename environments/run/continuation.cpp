#include "environments/run/run.hpp"
#include <algorithm>
#include <stdexcept>

namespace stsrl::run {
namespace {
using namespace sts;

void sample_encounters(GameContext& game) {
    if (game.act == 4) return;
    // The consumed prefix constrains the simulator's no-repeat draws. Do not look at the queued suffix.
    const int length = game.monsterList.size();
    const int weak = game.act == 1 ? 3 : 2;
    while (game.monsterList.size() > game.monsterListOffset) game.monsterList.pop_back();
    const int a = game.act - 1;
    using namespace MonsterEncounterPool;
    if (length == weak + 13) {
        game.populateMonsterList(weakEnemies[a], weakWeights[a], weakCount[a],
                                 std::max(0, weak - game.monsterListOffset));
        if (game.monsterList.size() == weak)
            game.populateFirstStrongEnemy(strongEnemies[a], strongWeights[a], strongCount[a]);
    }
    game.populateMonsterList(strongEnemies[a], strongWeights[a], strongCount[a], length - game.monsterList.size());
    while (game.eliteMonsterList.size() > game.eliteMonsterListOffset) game.eliteMonsterList.pop_back();
    // The simulator's elite pool is uniform, with immediate repeats excluded.
    while (game.eliteMonsterList.size() < 10) {
        const auto encounter = MonsterEncounterPool::elites[a][game.monsterRng.random(2)];
        if (game.eliteMonsterList.empty() || encounter != game.eliteMonsterList.back())
            game.eliteMonsterList.push_back(encounter);
    }
    if (game.act == 3 && game.ascension >= 20) {
        const auto boss = game.boss;
        do game.generateBoss(); while (game.boss != boss);
    }
}
}

void Run::observe_relics() {
    const auto see = [&](sts::RelicId relic) {
        const auto id = static_cast<std::size_t>(relic);
        if (id < revealed_relics_.size()) revealed_relics_.set(id);
    };
    for (const auto& relic : state_.relics.relics) see(relic.id);
    const auto& info = state_.info;
    switch (state_.screenState) {
    case sts::ScreenState::REWARDS:
        for (int i = 0; i < info.rewardsContainer.relicCount; ++i) see(info.rewardsContainer.relics[i]);
        break;
    case sts::ScreenState::SHOP_ROOM:
        for (auto relic : info.shop.relics) see(relic);
        break;
    case sts::ScreenState::BOSS_RELIC_REWARDS:
        for (auto relic : info.bossRelics) see(relic);
        break;
    default: break;
    }
}

Run Run::sample_continuation(std::mt19937_64& random) const {
    if (ended() || combat() || options_.empty()) throw std::logic_error("sampling requires a macro decision");
    auto sampled = *this;
    auto& game = sampled.state_;
    game.map = std::make_shared<sts::Map>(*state_.map);
    sampled.prefix_.clear();
    game.seed = random();
    for (auto* rng : {&game.aiRng, &game.cardRandomRng, &game.cardRng, &game.eventRng, &game.mathUtilRng,
                      &game.merchantRng, &game.miscRng, &game.monsterHpRng, &game.monsterRng, &game.neowRng,
                      &game.potionRng, &game.relicRng, &game.shuffleRng, &game.treasureRng})
        *rng = sts::Random(random());
    // Preserve the card stream's act-boundary bookkeeping, not its state.
    game.cardRng.counter = (game.act - 1) * 250;
    game.colorlessCardPool = sts::baseColorlessPool;
    sample_encounters(game);

    // The simulator can silently burn ineligible relics. Model the remaining pools from revealed
    // exclusions instead of letting the real seed's invisible removals enter the search.
    GameContext pools;
    pools.cc = game.cc;
    pools.relicRng = sts::Random(random());
    pools.initRelics();
    for (auto pool : {&GameContext::commonRelicPool, &GameContext::uncommonRelicPool, &GameContext::rareRelicPool,
                      &GameContext::shopRelicPool, &GameContext::bossRelicPool}) {
        std::erase_if(pools.*pool, [&](auto relic) { return revealed_relics_[static_cast<std::size_t>(relic)]; });
        game.*pool = std::move(pools.*pool);
    }
    if (game.screenState == ScreenState::TREASURE_ROOM) {
        // Chest size is revealed, but the loot roll is not.
        const auto size = game.info.chestSize;
        do game.setupTreasureRoom(); while (game.info.chestSize != size);
    }
    if (game.screenState == ScreenState::EVENT_SCREEN && game.curEvent == Event::DEAD_ADVENTURER)
        std::shuffle(game.info.rewards.begin() + game.info.phase, game.info.rewards.end(), random);
    return sampled;
}

std::uint32_t Run::macro_action(std::size_t choice) const { return options_.at(choice).bits; }

void Run::step_macro(std::uint32_t action) {
    const auto found = std::ranges::find(options_, action, &GameAction::bits);
    if (found == options_.end()) throw std::invalid_argument("illegal macro action identity");
    step(found - options_.begin());
}
}
