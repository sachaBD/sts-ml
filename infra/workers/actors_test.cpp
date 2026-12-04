// run_actors: work is completed, routed and owned correctly, and every failure surfaces as an error.
// No GPU or ONNX Runtime needed. Fakes run on Actor/server threads, so they report violations by throwing,
// which run_actors propagates to the test.
#include "infra/workers/actors.hpp"
#include <gtest/gtest.h>
#include <atomic>
#include <limits>
#include <map>
#include <mutex>
#include <thread>

using namespace stsrl::infra;
using namespace std::chrono_literals;

namespace {
constexpr int token_width = 8;

void require(bool condition, const char* violation) { if (!condition) throw std::runtime_error{violation}; }

// What the fakes observed, shared across threads.
struct Log {
    std::atomic<int> started{0}, finished{0}, evaluated{0}, alive{0}, most_alive{0};
    std::mutex mutex;
    std::map<std::thread::id, int> alive_per_thread;
    int most_alive_per_thread = 0;
};

// Requests `steps` waves of `wave` predictions. Each must come back to it, on the thread that created it,
// exactly once and in request order, carrying its own id and request number (the backend echoes them).
class FakeEpisode final : public Episode {
    Log& log_;
    const std::thread::id owner_ = std::this_thread::get_id();
    const int id_, wave_;
    int left_, step_ = 0;
    bool waiting_ = false, finished_ = false;
    std::vector<Tokens> requests_;

    void on_owner() const { require(std::this_thread::get_id() == owner_, "episode used off its Actor thread"); }
    float number(int request) const { return float(step_ * wave_ + request); }
public:
    FakeEpisode(Log& log, int id, int steps, int wave, int width = token_width)
        : log_{log}, id_{id}, wave_{wave}, left_{steps}, requests_(wave, Tokens{std::vector<float>(2 * width), 2, 1}) {
        for (auto& tokens : requests_) tokens.data[0] = float(id + 1) / 1000;
        const int alive = ++log_.alive;
        for (int seen = log_.most_alive; seen < alive && !log_.most_alive.compare_exchange_weak(seen, alive);) {}
        std::lock_guard lock{log_.mutex};
        log_.most_alive_per_thread = std::max(log_.most_alive_per_thread, ++log_.alive_per_thread[owner_]);
    }
    ~FakeEpisode() override {
        --log_.alive;
        std::lock_guard lock{log_.mutex};
        --log_.alive_per_thread[owner_];
    }
    std::span<const Tokens> advance() override {
        on_owner();
        require(!waiting_ && !finished_, "advanced while waiting or finished");
        if (!left_) return {};
        waiting_ = true;
        for (int r = 0; r < wave_; ++r) requests_[r].data[1] = number(r);
        return requests_;
    }
    void evaluated(std::span<const Prediction> predictions) override {
        on_owner();
        require(waiting_ && int(predictions.size()) == wave_, "predictions without their requests");
        for (int r = 0; r < wave_; ++r)
            require(predictions[r].value == float(id_ + 1) / 1000 && predictions[r].logits == std::vector<float>{number(r)},
                    "prediction misrouted");
        waiting_ = false; --left_; ++step_; log_.evaluated += wave_;
    }
    void finish() override {
        on_owner();
        require(!waiting_ && !left_ && !finished_, "finished early or twice");
        finished_ = true; ++log_.finished;
    }
    std::string label() const override { return "fake-" + std::to_string(id_); }
};

// `count` episodes; episode i makes steps(i) waves of `wave` requests.
NextEpisode episodes(Log& log, int count, std::function<int(int)> steps = [](int i) { return i % 19; }, int wave = 1) {
    return [&log, count, steps, wave]() -> std::unique_ptr<Episode> {
        const int id = log.started++;
        return id < count ? std::make_unique<FakeEpisode>(log, id, steps(id), wave) : nullptr;
    };
}
const auto three_steps = [](int) { return 3; };  // every episode needs inference before it can finish
int total_steps(int count) { int n = 0; for (int i = 0; i < count; ++i) n += i % 19; return n; }

std::vector<Prediction> echo(std::span<const Input> inputs) {
    std::vector<Prediction> out;
    for (const auto& input : inputs) out.push_back({input.tokens->data[0], {input.tokens->data[1]}});
    return out;
}

class FakeBackend final : public Backend {
public:
    using Evaluate = std::function<std::vector<Prediction>(std::span<const Input>)>;
    using Prepare = std::function<void(const Tokens&, std::vector<std::uint16_t>&)>;
    explicit FakeBackend(Evaluate evaluate = echo, Prepare prepare = {}, int lanes = 1,
                         std::function<bool(const Tokens&)> accepts = {}, int batch = 7, int width = token_width)
        : evaluate_{std::move(evaluate)}, prepare_{std::move(prepare)}, lanes_{lanes},
          accepts_{std::move(accepts)}, batch_{batch}, width_{width} {}
    std::string name() const override { return "fake"; }
    int width() const override { return width_; }
    int max_batch() const override { return batch_; }
    bool accepts(const Tokens& t) const override { return !accepts_ || accepts_(t); }
    int lanes() const override { return lanes_; }
    void prepare(const Tokens& t, std::vector<std::uint16_t>& packed) const override { if (prepare_) prepare_(t, packed); else packed.clear(); }
    std::vector<Prediction> evaluate(std::span<const Input> inputs) override { return evaluate_(inputs); }
private:
    Evaluate evaluate_;
    Prepare prepare_;
    int lanes_;
    std::function<bool(const Tokens&)> accepts_;
    int batch_, width_;
};

ActorConfig small(int slots = 3) {
    ActorConfig c;
    c.actors = 4; c.slots = slots; c.timeout = 2s; c.shutdown_timeout = 1s;
    return c;
}

// run_actors must fail with `error`, and no episode may outlive it.
void expect_error(const ActorConfig& config, Log& log, NextEpisode next, FakeBackend backend, const std::string& error) {
    try {
        run_actors(config, std::move(next), backend);
        FAIL() << "expected an error containing: " << error;
    } catch (const std::exception& e) {
        EXPECT_NE(std::string{e.what()}.find(error), std::string::npos) << e.what();
    }
    EXPECT_EQ(log.alive, 0) << "episodes outlived run_actors";
}
}  // namespace

// --- Correctness -------------------------------------------------------------------------------------------

class CompletesAllWork : public testing::TestWithParam<std::tuple<int, int, int>> {};  // (slots, batch, lanes)

TEST_P(CompletesAllWork, EveryRequestAnsweredOnceAndCapacityRespected) {
    const auto [slots, batch, lanes] = GetParam();
    Log log;
    FakeBackend backend{echo, {}, lanes, {}, batch};
    run_actors(small(slots), episodes(log, 100), backend);
    EXPECT_EQ(log.finished, 100);
    EXPECT_EQ(log.evaluated, total_steps(100));
    EXPECT_EQ(log.alive, 0);
    EXPECT_LE(log.most_alive, 4 * slots);
    EXPECT_LE(log.most_alive_per_thread, slots);
}
// Slots fewer/more than a batch; slots are reused as episodes finish; one or two server lanes.
INSTANTIATE_TEST_SUITE_P(SlotsAndBatches, CompletesAllWork,
                         testing::Combine(testing::Values(1, 2, 3), testing::Values(2, 17), testing::Values(1, 2)));

TEST(Actors, LanesEvaluateConcurrentlyUpToTheirCount) {
    for (int lanes : {1, 2, 3}) {
        Log log;
        std::atomic<int> running{0}, most{0};
        FakeBackend backend{[&](std::span<const Input> inputs) {
            const int now = ++running;
            for (int seen = most; seen < now && !most.compare_exchange_weak(seen, now);) {}
            std::this_thread::sleep_for(1ms);  // long enough for another lane to gather a batch
            --running;
            return echo(inputs);
        }, {}, lanes, {}, 2};
        run_actors(small(3), episodes(log, 100, three_steps), backend);
        EXPECT_EQ(log.finished, 100);
        EXPECT_EQ(most, lanes) << "lanes must overlap, and never exceed the backend's count";
    }
}

TEST(Actors, RoutesDifferentTokenWidthsToSeparateBatches) {
    Log log;
    const auto checked_echo = [](int width) {
        return [width](std::span<const Input> inputs) {
            for (const auto& input : inputs)
                require(input.tokens->data.size() == std::size_t(input.tokens->count * width), "wrong token width");
            return echo(inputs);
        };
    };
    constexpr int wider = token_width + 1;
    FakeBackend normal{checked_echo(token_width)}, wide{checked_echo(wider), {}, 1, {}, 7, wider};
    run_actors(small(), [&]() -> std::unique_ptr<Episode> {
        const int id = log.started++;
        if (id >= 20) return nullptr;
        return std::make_unique<FakeEpisode>(log, id, 3, 1, id % 2 ? wider : token_width);
    }, {&normal, &wide});
    EXPECT_EQ(log.finished, 20);
    EXPECT_EQ(log.evaluated, 60);
}

TEST(Actors, RepliesFindTheirRequestByIndex) {
    constexpr int wave = 4;
    Log log;
    FakeBackend backend{[](std::span<const Input> inputs) {
        // Lanes answer one request each, the later ones in a wave sooner.
        const int request = int(inputs[0].tokens->data[1]) % wave;
        std::this_thread::sleep_for(std::chrono::milliseconds(wave - request));
        return echo(inputs);
    }, {}, wave, {}, 1};
    run_actors(small(2), episodes(log, 16, three_steps, wave), backend);
    EXPECT_EQ(log.finished, 16);
    EXPECT_EQ(log.evaluated, 16 * 3 * wave);
}

TEST(Actors, PrepareRunsOnOwnerAndPackedInputStaysStable) {
    Log log;
    FakeBackend backend{[](std::span<const Input> inputs) {
        std::this_thread::sleep_for(1ms);  // Actors must not touch pending buffers meanwhile
        for (const auto& input : inputs)
            require(input.packed.size() == 2 && input.packed[0] == std::uint16_t(input.tokens->data[0] * 1000 + .5f) &&
                    input.packed[1] == std::uint16_t(input.tokens->data[1]), "packed input changed while pending");
        return echo(inputs);
    }, [&log](const Tokens& tokens, std::vector<std::uint16_t>& packed) {
        std::lock_guard lock{log.mutex};
        require(log.alive_per_thread[std::this_thread::get_id()] > 0, "prepare ran off the owning Actor");
        packed = {std::uint16_t(tokens.data[0] * 1000 + .5f), std::uint16_t(tokens.data[1])};
    }};
    run_actors(small(), episodes(log, 40), backend);
    EXPECT_EQ(log.finished, 40);
}

TEST(Actors, CountersCountEveryRequestOnceAndTimeWithinWallTime) {
    Log log;
    const auto slow = [](std::span<const Input> inputs) { std::this_thread::sleep_for(1ms); return echo(inputs); };
    FakeBackend odd{slow, {}, 1, [](const Tokens& t) { return int(t.data[0] * 1000 + .5f) % 2 == 1; }}, rest{slow};
    Counters last;
    auto config = small();
    config.on_counters = [&last](const Counters& counters) { last = counters; };
    const auto started = std::chrono::steady_clock::now();
    run_actors(config, episodes(log, 100), std::vector<Backend*>{&odd, &rest});
    const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;

    ASSERT_EQ(last.actors.size(), std::size_t(config.actors));
    long requests = 0;
    for (const auto& a : last.actors) { requests += a.requests; EXPECT_LE(a.blocked, elapsed); }
    EXPECT_EQ(requests, log.evaluated) << "the final counters count every request exactly once";

    ASSERT_EQ(last.queues.size(), 2u);
    requests = 0;
    for (const auto& q : last.queues) {
        requests += q.requests;
        EXPECT_LE(q.waited, q.requests * elapsed);
        EXPECT_EQ(q.depth, 0u);
        EXPECT_GT(q.peak_depth, 0u);
        EXPECT_LE(q.peak_depth, std::size_t(config.actors * config.slots));
    }
    EXPECT_EQ(requests, log.evaluated) << "every request leaves exactly one queue";

    ASSERT_EQ(last.lanes.size(), 2u);
    requests = 0;
    for (const auto& l : last.lanes) { requests += l.requests; EXPECT_LE(l.requests, l.capacity); EXPECT_LE(l.busy, elapsed); }
    EXPECT_EQ(requests, log.evaluated) << "every request is evaluated by exactly one lane";
}

TEST(Actors, QueueDepthExcludesEvaluatingBatchAndPeakSurvivesDrain) {
    Log log;
    std::atomic<bool> sampled{false};
    FakeBackend backend{[&](std::span<const Input> inputs) {
        const auto deadline = std::chrono::steady_clock::now() + 3s;
        while (!sampled && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
        require(sampled, "no counters published while evaluation was blocked");
        return echo(inputs);
    }, {}, 1, {}, 1};
    auto config = small(4);
    config.actors = 1;
    config.timeout = 5s;
    std::vector<Counters> snapshots;
    config.on_counters = [&](const Counters& counters) {
        snapshots.push_back(counters);
        sampled = true;
    };
    run_actors(config, episodes(log, config.slots, [](int) { return 1; }), backend);

    ASSERT_GE(snapshots.size(), 2u);
    const auto& waiting = snapshots.front().queues.at(0);
    const auto& drained = snapshots.back().queues.at(0);
    EXPECT_EQ(waiting.depth, std::size_t(config.slots - 1)) << "the evaluating request is no longer queued";
    EXPECT_GE(waiting.peak_depth, waiting.depth);
    EXPECT_LE(waiting.peak_depth, std::size_t(config.slots));
    EXPECT_EQ(drained.depth, 0u);
    EXPECT_EQ(drained.peak_depth, waiting.peak_depth) << "draining must not reset the high-water mark";
}

TEST(Actors, NoEpisodes) {
    Log log;
    FakeBackend backend;
    run_actors(small(), episodes(log, 0), backend);
    EXPECT_EQ(log.finished, 0);
}

TEST(Actors, FewerEpisodesThanActorsStillExits) {
    Log log;
    FakeBackend backend;
    run_actors(small(), episodes(log, 2), backend);
    EXPECT_EQ(log.finished, 2);
}

// --- Failures surface as errors, and nothing is recorded as finished ---------------------------------------

TEST(ActorFailures, BackendThrows) {
    Log log;
    expect_error(small(), log, episodes(log, 20, three_steps), FakeBackend{[](auto) -> std::vector<Prediction> {
        throw std::runtime_error{"backend failure"};
    }}, "backend failure");
    EXPECT_EQ(log.finished, 0);
}

TEST(ActorFailures, OneLaneFailsWhileAnotherStillOwnsInputs) {
    Log log;
    std::atomic<int> calls{0};
    std::atomic<bool> failed{false};
    FakeBackend backend{[&](auto inputs) {
        if (calls++ != 0) {
            failed = true;
            throw std::runtime_error{"lane failed"};
        }
        while (!failed) std::this_thread::sleep_for(1ms);
        std::this_thread::sleep_for(10ms);  // cancellation must not destroy the first lane's borrowed tokens
        require(log.alive > 0, "episodes freed before both lanes returned");
        return echo(inputs);
    }, {}, 2, {}, 2};
    expect_error(small(3), log, episodes(log, 40, three_steps), std::move(backend), "lane failed");
}

TEST(ActorFailures, WrongPredictionCount) {
    Log log;
    expect_error(small(), log, episodes(log, 20), FakeBackend{[](auto) { return std::vector<Prediction>{}; }},
                 "prediction count mismatch");
}

TEST(ActorFailures, NonFinitePrediction) {
    Log log;
    expect_error(small(), log, episodes(log, 20), FakeBackend{[](auto inputs) {
        auto out = echo(inputs);
        out[0].value = std::numeric_limits<float>::quiet_NaN();
        return out;
    }}, "invalid prediction");
}

TEST(ActorFailures, EpisodeSourceThrows) {
    Log log;
    auto next = episodes(log, 20);
    expect_error(small(), log, [&]() -> std::unique_ptr<Episode> {
        if (log.started >= 3) throw std::runtime_error{"start failure"};
        return next();
    }, FakeBackend{}, "start failure");
}

// A stall must fail loudly, never hang. Which watchdog notices first (the actor's request timer or the supervisor's
// heartbeat) is a race by design, so any timeout counts. Margins are 10x so a busy machine cannot flip the outcome.
constexpr auto watchdog = 10ms, stall = 100ms;

TEST(ActorFailures, StalledInferenceTimesOutAndKeepsItsEpisodesAlive) {
    Log log;
    auto config = small();
    config.timeout = watchdog;
    expect_error(config, log, episodes(log, 20, three_steps), FakeBackend{[&log](auto inputs) {
        std::this_thread::sleep_for(stall);
        // The backend may still be reading these episodes' tokens: freeing them now would be use-after-free.
        require(log.alive > 0, "episodes freed while their request was pending");
        return echo(inputs);
    }}, "timeout");
    EXPECT_EQ(log.finished, 0);
}

TEST(ActorFailures, StalledEpisodeTimesOut) {
    struct Stalls final : Episode {
        Log& log;
        explicit Stalls(Log& l) : log{l} {}
        std::span<const Tokens> advance() override { std::this_thread::sleep_for(stall); return {}; }
        void evaluated(std::span<const Prediction>) override {}
        void finish() override { ++log.finished; }
        std::string label() const override { return "stalls"; }
    };
    Log log;
    auto config = small();
    config.timeout = watchdog;
    expect_error(config, log, [&]() -> std::unique_ptr<Episode> {
        return log.started++ == 0 ? std::make_unique<Stalls>(log) : nullptr;
    }, FakeBackend{}, "timeout");
    EXPECT_EQ(log.finished, 0);
}

TEST(ActorFailures, InvalidConfig) {
    Log log;
    expect_error(small(0), log, episodes(log, 1), FakeBackend{}, "workers:");
    expect_error(small(), log, episodes(log, 1), FakeBackend{echo, {}, 0}, "invalid actor configuration");  // no lanes
}

// A backend call that never returns cannot be interrupted: the process must exit rather than hang.
TEST(ActorsDeathTest, HungBackendExitsProcess) {
    GTEST_FLAG_SET(death_test_style, "threadsafe");
    EXPECT_EXIT({
        Log log;
        auto config = small();
        config.timeout = 30ms; config.shutdown_timeout = 60ms;
        FakeBackend backend{[](auto) -> std::vector<Prediction> { for (;;) std::this_thread::sleep_for(1s); }};
        run_actors(config, episodes(log, 20, three_steps), backend);
    }, testing::ExitedWithCode(1), "shutdown timeout");
}

TEST(Actors, MixedBackendsPreserveRepliesWithoutWideWorkBlockingNarrow) {
    {
        Log log;
        std::atomic<int> fast_calls{0}, fast_rows{0}, wide_rows{0};
        const auto fits = [](const Tokens& t) { return (int(t.data[0] * 1000 + .5f) + int(t.data[1])) % 2 == 0; };
        FakeBackend narrow{[&](auto inputs) {
            require(inputs.size() <= 7, "narrow batch too large");
            for (const auto& i : inputs) require(fits(*i.tokens) && i.packed.size() == 1, "wrong narrow request");
            ++fast_calls; fast_rows += inputs.size();
            return echo(inputs);
        }, [](const Tokens&, auto& packed) { packed.assign(1, 1); }, 2, fits, 7};
        FakeBackend wide{[&](auto inputs) {
            require(inputs.size() <= 2, "wide batch too large");
            for (const auto& i : inputs) require(!fits(*i.tokens) && i.packed.size() == 2, "wrong wide request");
            const auto deadline = std::chrono::steady_clock::now() + 1s;
            while (fast_calls < 2 && std::chrono::steady_clock::now() < deadline) std::this_thread::sleep_for(1ms);
            require(fast_calls >= 2, "wide work blocked narrow lanes");
            wide_rows += inputs.size();
            return echo(inputs);
        }, [](const Tokens&, auto& packed) { packed.assign(2, 1); }, 1,
           [](const Tokens&) { return true; }, 2};
        run_actors(small(7), episodes(log, 100), {&narrow, &wide});
        EXPECT_EQ(log.finished, 100);
        EXPECT_EQ(log.evaluated, total_steps(100));
        EXPECT_EQ(fast_rows + wide_rows, total_steps(100));
        EXPECT_GT(fast_rows, 0);
        EXPECT_GT(wide_rows, 0);
        EXPECT_EQ(log.alive, 0);
    }
}

TEST(ActorFailures, ARequestNoBackendAcceptsIsAFailure) {
    Log log;
    const auto even = [](const Tokens& t) { return int(t.data[0] * 1000 + .5f) % 2 == 0; };
    FakeBackend narrow{echo, {}, 1, even};
    expect_error(small(), log, episodes(log, 20), std::move(narrow), "no backend accepts");
}
