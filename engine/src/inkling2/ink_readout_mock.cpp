// GPU-free test double behind the real serve loop. No model or tokenizer is downloaded.
#include <cstdio>
#include <cstdlib>
static void sample_probe() {
    std::fputs("TEST_SAMPLE\n", stderr);
    if (std::getenv("INK_READOUT_TRAP_SAMPLE")) std::abort();
}
#define INKLING_TEST_SAMPLE_PROBE sample_probe
#include "ink_serve.h"

namespace {
constexpr int V = 512;
void require(bool ok) { if (!ok) std::abort(); }
class ReadoutBackend final : public ink2::InkBackend {
    struct Checkpoint { std::vector<int32_t> prefix; uint64_t recurrent = 0; };
    std::vector<int32_t> global[2];
    uint64_t recurrent[2] = {};
    int position[2] = {};
    Checkpoint prompt[2];
    bool kv_failed = false;
    int drafts() {
        std::fputs("TEST_DRAFT\n", stderr);
        if (std::getenv("INK_READOUT_TRAP_DRAFT")) std::abort();
        return 0;
    }
public:
    const char* backend_name() const noexcept override { return "readout-test"; }
    std::string device_info() const override { return "mock"; }
    ink2::BackendStats stats() const override { return {}; }
    bool init(const ink2::InkModelFile&, const ink2::BackendOpts&, std::string&) override { return true; }
    bool alloc_slot(int s, int, ink2::KvDtype, std::string&) override { reset_slot(s); return true; }
    void free_slot(int s) override { reset_slot(s); }
    void reset_slot(int s) override { global[s].clear(); recurrent[s] = 0; position[s] = 0; prompt[s] = {}; }
    void snapshot_slot(int) override {}
    void rollback_slot(int, int) override { std::abort(); }
    bool selfcheck(std::string&) override { return true; }
    bool last_failure_is_kv_growth() const override { return kv_failed; }
    int kv_capacity_tokens() const override { return 3; }
    bool dspark_ready() const override { return std::getenv("INK_READOUT_DRAFTER") != nullptr; }
    bool supports_batched_dspark() const noexcept override { return dspark_ready(); }
    int dspark_draft(int, int32_t, int, int, int32_t*, std::string&) override { return drafts(); }
    int dspark_spec_step_greedy(int, int32_t, int, int, int32_t*, int*, std::string&) override { return drafts(); }
    int dspark_spec_step_batched_greedy(int, const int*, const int32_t*, const int*, const int*, int,
                                      int32_t*, int*, int*, std::string&) override { return drafts(); }
    bool save_prompt_checkpoint(int s, int n) override {
        require(position[s] == n);
        if (std::getenv("INK_READOUT_NO_CHECKPOINT")) return false;
        prompt[s] = {std::vector<int32_t>(global[s].begin(), global[s].begin() + n), recurrent[s]};
        return true;
    }
    bool restore_prompt_checkpoint(int s, int n) override {
        if (prompt[s].prefix.empty() || static_cast<int>(prompt[s].prefix.size()) != n) return false;
        require(global[s].size() >= prompt[s].prefix.size());
        require(std::equal(prompt[s].prefix.begin(), prompt[s].prefix.end(), global[s].begin()));
        position[s] = n;
        recurrent[s] = prompt[s].recurrent;
        return true;
    }
    bool supports_candidates() const noexcept override { return true; }
    bool forward_batch_cand(const ink2::StepBatch& b, ink2::CandRows& out, std::string& err) override {
        std::fputs("TEST_CANDIDATES\n", stderr);
        require(!b.readout_only);
        std::vector<float> logits(static_cast<size_t>(b.count_logits()) * V);
        if (!forward_batch(b, logits.data(), nullptr, err)) return false;
        out.rows = b.count_logits(); out.k = kInkCandidates;
        out.val.assign(static_cast<size_t>(out.rows) * out.k, 0);
        out.idx.assign(static_cast<size_t>(out.rows) * out.k, 0);
        out.finite.assign(out.rows, 1);
        for (int row = 0; row < out.rows; ++row) for (int id = 0; id < out.k; ++id) {
            out.val[row * out.k + id] = logits[row * V + id];
            out.idx[row * out.k + id] = id;
        }
        return true;
    }
    bool forward_batch(const ink2::StepBatch& b, float* logits, ink2::TapCapture*, std::string& err) override {
        kv_failed = false;
        if (b.readout_only) require(!b.capture_taps);
        if (std::getenv("INK_READOUT_SLOW")) std::this_thread::sleep_for(std::chrono::milliseconds(2));
        int row = 0;
        std::fprintf(stderr, "TEST_FORWARD readout=%d taps=%d rows=", b.readout_only, b.capture_taps);
        for (int i = 0; i < b.n_tokens; ++i) {
            const int s = b.slot_ids[i], p = b.pos[i];
            require(position[s] == p); // verifies full recurrent/KV restore, not just prompt identity
            global[s].resize(p + 1);
            global[s][p] = b.token_ids[i];
            if (global[s][0] == 414 && p >= 3) {
                kv_failed = true;
                err = "mock KV exhausted after partial forward";
                std::fputc('\n', stderr);
                return false;
            }
            recurrent[s] = recurrent[s] * 131 + b.token_ids[i];
            ++position[s];
            if (!b.want_logits[i]) continue;
            std::fprintf(stderr, "%d,", s);
            const int marker = global[s][0];
            if (marker != 413) {
                const int width = marker == 412 ? 128 : V; // intentionally short / missing rows must fail
                for (int id = 0; id < width; ++id)
                    logits[row * V + id] = id < 128 ? 1000.0f - id : static_cast<float>(recurrent[s] % 1000) * 0.001f + id * 0.0001f;
                if (marker == 410) logits[row * V + 499] = std::numeric_limits<float>::quiet_NaN();
                if (marker == 411) logits[row * V + 499] = std::numeric_limits<float>::infinity();
            }
            ++row;
        }
        std::fputc('\n', stderr);
        return true;
    }
};
}

int main() {
    ink2::InkModelFile model;
    model.m.c.vocab_unpadded = V;
    model.m.c.eos_token_id = V - 1;
    model.m.c.eot_token_id = V - 1;
    ink2::ServeConfig cfg;
    cfg.bopts.parallel = std::getenv("INK_READOUT_SINGLE_SLOT") ? 1 : 2;
    cfg.bopts.chunk = 8; // always exercise chunked prefill
    cfg.bopts.max_ctx = 1024;
    cfg.anti_loop = false;
    cfg.draft_mode = "auto";
    ReadoutBackend backend;
    const int rc = ink2::run_serve_loop(cfg, model, backend);
    ink2::leave_after_quit(rc);
}
