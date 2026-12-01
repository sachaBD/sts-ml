#pragma once
// Value-of-information search, the "correlated" selector of this directory's Python (decision_table.py) over the
// real simulator. One network evaluation at a time: it probes the frontier step whose expected root uplift is
// largest, and plays once no probe is expected to add more than `price` win probability.
#include "agents/combat/search/search.hpp"

namespace stsrl::search::voi {
// tree_estimates.EstimateConfig with a fixed action SD (estimation.ObservationModel.fixed_action_sd).
struct ObservationModel {
    double prior_scale;  // win probability per logit of gap from the leading action
    double shared_sd, nn_sd, world_sd, action_sd;
};

struct Settings {
    double price;  // win probability one evaluation must be expected to add
    int shortlist;  // actions kept at each node, by logit
    ObservationModel model;
    int max_worlds = 8, max_depth = 8;

    void validate() const;  // throws on settings out of range
};

// The factory's simulations cap the probes per decision; 0 plays the network's leading action.
// The policy target moves each shortlisted logit by its value's revision over its prior, in logits:
// (posterior - prior) / prior_scale, so a decision without probes targets the network's own policy.
SearchFactory factory(const Settings&);
}  // namespace stsrl::search::voi
