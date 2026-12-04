#include "game/GameContext.h"
#include <gtest/gtest.h>
#include <stdexcept>

TEST(FullRunRelicPools, ExhaustedRelicPoolsUseTheirFallbacks) {
    sts::GameContext game{sts::CharacterClass::IRONCLAD, 1, 20};
    game.commonRelicPool.clear();
    game.uncommonRelicPool.clear();
    game.rareRelicPool.clear();
    game.bossRelicPool.clear();
    game.shopRelicPool.clear();

    for (const auto tier : {sts::RelicTier::COMMON, sts::RelicTier::UNCOMMON,
                            sts::RelicTier::RARE, sts::RelicTier::SHOP}) {
        EXPECT_EQ(game.returnRandomRelic(tier), sts::RelicId::CIRCLET);
    }
    EXPECT_EQ(game.returnRandomRelic(sts::RelicTier::BOSS), sts::RelicId::RED_CIRCLET);
}

TEST(FullRunSimulatorLimits, BuyingAtDeckCapacityPreservesTheDeckAndGold) {
    sts::GameContext game{sts::CharacterClass::IRONCLAD, 1, 20};
    game.deck.obtain(game, sts::CardId::STRIKE_RED, sts::Deck::MAX_SIZE - game.deck.size());
    game.info.shop.cards[0] = sts::CardId::BASH;
    game.info.shop.cardPrice(0) = 60;
    const int gold = game.gold;
    const int transformable = game.deck.getTransformableCount();

    EXPECT_THROW(game.info.shop.buyCard(game, 0), std::length_error);
    EXPECT_EQ(game.deck.size(), sts::Deck::MAX_SIZE);
    EXPECT_EQ(game.deck.getTransformableCount(), transformable);
    EXPECT_EQ(game.gold, gold);
    EXPECT_EQ(game.info.shop.cardPrice(0), 60);
}
