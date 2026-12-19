"""Listwise local relevance prior. All inputs are available in a single search"""

import json, sys, time
import numpy as np
from pathlib import Path
import torch
from torch import nn
from common import Groups
from fit2 import matrix

FEATURES = """size new_model p p_rk p_z p_mx p_mean p_sd p_share p_log_z p_desc p_near_0_005 age age_rk age_z age_d age_absmed age_iq price price_rk price_z price_d price_mean price_sd price_dmed price_absmed price_iq price_robust price_near_0_04 price_zero price_zeros price_precision price_nines hist share ratio seen seen_count seen_in_group seen_share cat_hist hcat_adj hitem_adj abs_ratio abs_rk ratio_price median_vs_search
lx_q_ntok lx_len lx_ntok lx_upper lx_latin lx_hidden lx_new lx_used lx_bundle lx_cov lx_scov lx_sjac lx_extra lx_num_miss lx_substr lx_first lx_char lx_tfidf lx_unique lx_typ lx_close lx_dupes lx_hi lx_hi_delta lx_char_rk lx_char_z lx_tfidf_rk lx_tfidf_z lx_cov_z lx_scov_z lx_typ_z lx_hi_z lx_ntok_rk lx_unique_z
em_cos em_typ em_max em_dup em_dp em_hi em_sd em_mass em_dq em_cos_rk em_cos_z em_cos_d em_cos_mx em_cos_mean em_cos_sd em_typ_rk em_typ_z
it_rel it_rank it_dev it_p_abs it_sep it_query_lp it_query_abs it_high_abs it_price_lp it_sameprice_p it_sameprice_sim it_cheaper it_dominators
wd_coverage wd_idf wd_bm25 wd_span wd_offset wd_purity wd_pair wd_num_extra wd_num_dist wd_variant wd_part wd_promo wd_latin_hit wd_latin_extra wd_detail_freq wd_detail_ctr wd_detail_max wd_idf_rank wd_idf_z wd_bm_gap wd_better wd_stronger
ad_score ad_shift ad_rank ad_desc ad_mean ad_sd ad_z ad_dmax ad_share ad_ratio ad_joint ad_rank_joint ad_gap ad_intent_rank ad_price ad_text ad_skew ad_corr ad_sep""".split()

CTX = """ss_n_sec ss_n_shared ss_n_sameq ss_n_res ss_n_z ss_late_z ss_n2_res ss_p_sec ss_p_res ss_p_z ss_fwd_delta ss_back_delta cx_frac cx_prev_z cx_samehistory cx_count cx_n_frac cx_maxz cx_near_dt cx_after_z sq_z sq_z45 sq_z180 sq_prev_z sq_peak_z sq_peak_strength sq_peak_dt sq_persist sq_new_z sq_new_e sq_new_abs jp_err jp_z jp_dp jp_sec jp_rel jp_sig jp_lag jp_next jp_shares jp_recent jp_late_z jp_jump jp_z90 jp_z240 jp_max jp_max_z jp_max_dt jp_new jp_dist""".split()


def net(n):
    return nn.Sequential(
        nn.Linear(n, 96),
        nn.SiLU(),
        nn.Dropout(0.25),
        nn.Linear(96, 48),
        nn.SiLU(),
        nn.Dropout(0.15),
        nn.Linear(48, 1),
    )


def tensor(X, mu, sd):
    if X.shape[1] > len(FEATURES):
        part = X[:, len(FEATURES) :]
        missing = np.isnan(part)
        part[:] = np.arcsinh(np.nan_to_num(part))
        X = np.column_stack([X, missing.astype("f4")])
    return torch.from_numpy(np.ascontiguousarray(np.nan_to_num(np.clip((X - mu) / sd, -5, 5))))


def infer(model, x):
    model.eval()
    with torch.inference_mode():
        return torch.cat([model(xi).ravel() for xi in x.split(32768)]).numpy().astype(float)


def main(day, epochs, tag, seed):
    torch.manual_seed(seed)
    torch.set_num_threads(5)
    meta = np.load("meta.npz")
    d = meta["day"]
    keys = [
        (p, k)
        for p in "fixed lex lex_rel emb emb_rel intent words recal".split()
        for k in np.load(p + ".npz").files
        if k in FEATURES
    ]
    assert len(keys) == len(FEATURES)
    if tag.startswith("deep"):
        keys += [
            (p, k)
            for p in "session context sequence jumps".split()
            for k in np.load(p + ".npz").files
            if k in CTX
        ]
    Path("preds").mkdir(exist_ok=True)
    folder = Path("validation_models" if day in (3, 4) else "models")
    tr = np.flatnonzero(d < day)
    va = np.flatnonzero(d == day if day in (3, 4) else d >= 8)
    gt = Groups(meta["group"][tr])
    gv = Groups(meta["group"][va])
    X, _ = matrix([], tr, keys)
    if tag in ("deep2", "deep2d3"):
        from history import censor

        lag = np.random.default_rng(seed + 100).choice(
            5, len(gt.st), p=[0.203, 0.211, 0.193, 0.207, 0.186]
        )[gt.g]
        censor(X, keys, gt, lag)
    if len(keys) > len(FEATURES):
        block = X[:, len(FEATURES) :]
        stats = np.column_stack(
            [X[:, : len(FEATURES)], np.arcsinh(np.nan_to_num(block)), np.isnan(block).astype("f4")]
        )
        mu = np.nanmean(stats, 0)
        sd = np.maximum(0.17, np.nanstd(stats, 0))
        sd[: len(FEATURES)] = np.maximum(1e-5, np.nanstd(stats[:, : len(FEATURES)], 0))
        del stats
    else:
        mu = np.nanmean(X, 0)
        sd = np.maximum(1e-5, np.nanstd(X, 0))
    x = tensor(X, mu, sd)
    del X
    xv = tensor(matrix([], va, keys)[0], mu, sd)
    y = meta["y"][tr].astype(float)
    wt = torch.tensor(y / gt.dcg(y, y)[gt.g] * np.where(d[tr] >= 3, 1.35, 1), dtype=torch.float32)
    model = net(x.shape[1])
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.025)
    rng = np.random.default_rng(seed)
    # Mini-batches of whole searches
    starts = np.r_[gt.st[::130], len(y)]
    tick = time.time()
    avg = []
    for ep in range(epochs):
        model.train()
        if ep == epochs - 2:
            opt.param_groups[0]["lr"] = 0.0006
        for bi in rng.permutation(len(starts) - 1):
            lo, hi = starts[bi : bi + 2]
            idx = torch.from_numpy((gt.g[lo:hi] - gt.g[lo]).astype("i8"))
            opt.zero_grad(set_to_none=True)
            z = model(x[lo:hi]).flatten().clamp(-12, 12)
            den = z.new_zeros(130).index_add_(0, idx, z.exp())
            loss = ((den[idx].log() - z) * wt[lo:hi]).sum() / 130
            loss.backward()
            opt.step()
        if ep >= epochs - 5:
            avg.append({k: v.clone() for k, v in model.state_dict().items()})
        if day in (3, 4):
            pred = infer(model, xv)
            print(
                ep + 1,
                gv.ndcg(meta["y"][va], pred).mean(),
                round(time.time() - tick, 1),
                flush=True,
            )
    model.load_state_dict({k: torch.stack([snap[k] for snap in avg]).mean(0) for k in avg[0]})
    preds = infer(model, xv)
    if day in (3, 4):
        print("averaged", gv.ndcg(meta["y"][va], preds).mean())
    (folder / (tag + ".json")).write_text(json.dumps(keys))
    np.savez(
        folder / (tag + ".npz"),
        mu=mu,
        sd=sd,
        **{k: v.detach().numpy() for k, v in model.state_dict().items()},
    )
    np.save("preds/" + tag + "_" + str(day) + ".npy", preds)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
