#pragma once
#include "game/GameContext.h"
#include <nlohmann/json.hpp>

namespace stsrl::run {
sts::GameContext megacrit_position(const nlohmann::json& position);
}
