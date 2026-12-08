import math
import torch
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import pickle
import pandas as pd
from scripts.convert_to_gpu import gpu
from scripts.convert_to_gpu_and_tensor import gpu_t
from scripts.convert_to_gpu_scalar import gpu_ts
from scripts.convert_to_cpu import cpu
from scripts.ld_regularisation import regularize_ld
import os

matplotlib.use('Agg')


def save_object(obj, filename):
    with open(filename, 'wb') as output:  # Overwrites any existing file.
        pickle.dump(obj, output, 4)

def load_object(filename):
    with open(filename, 'rb') as input:   # Overwrites any existing file.
        obj = pickle.load(input)
    return obj


def cond_prob(M, K, bp):
    total = 0
    for k in M:
        if len(k)==K:
            total += np.squeeze(M[k])
    pip = np.zeros(bp)

    for k in M:
        if len(k)==K:
            for j in k:
                pip[j] += np.squeeze(M[k])
    pip = pip/total

    return pip

def find_cond_prob_constrained_causal_no_dup(given, n_caus, M, bp, cred_set):

    cred = []
    for c in cred_set:
        cred+=c
    cred = set(cred)
    total = 0
    ss = given[:]
    # float64, NOT np.array([0]*bp): that is int64, and these accumulate
    # unnormalised Bayes factors. Adding a float to an int64 array silently
    # truncates it (so a BF below 1 becomes 0), and a value past int64
    # raises OverflowError - which is what a larger sparse_concrete does,
    # because it explores more configurations and pushes the memo higher.
    p = np.zeros(bp, dtype=np.float64)

    for k in M:
        tag = True
        if tag:
            if all([s in k for s in ss]):
                total+=M[k]
                for kk in k:
                    if kk not in given and kk not in cred:
                        p[kk] += M[k]


    p = p/total

    p = p.squeeze()
    index_max = np.argmax(p)

    return index_max, p[index_max],p

def find_cond_prob_constrained_causal(given, n_caus, M, bp):

    total = 0
    ss = given[:]
    # float64, NOT np.array([0]*bp): that is int64, and these accumulate
    # unnormalised Bayes factors. Adding a float to an int64 array silently
    # truncates it (so a BF below 1 becomes 0), and a value past int64
    # raises OverflowError - which is what a larger sparse_concrete does,
    # because it explores more configurations and pushes the memo higher.
    p = np.zeros(bp, dtype=np.float64)

    for k in M:
            if all([s in k for s in ss]):
                total+=M[k]
                for kk in k:
                    if kk not in given:
                        p[kk] += M[k]


    p = p/total

    p = p.squeeze()
    index_max = np.argmax(p)

    return index_max, p[index_max],p


def cond_stepwise_causal(M, mean_memo, pip, prior_causal, threshold, Z, LD,\
                         n_sub, sigma_sq, p0, bp, allow_dup):
    """ Create key set.
    """

    ind       = np.argsort(pip)[::-1]

    start_set = sorted(ind[:1])

    if pip[start_set[0]]<threshold:
        return []

    for nn in range(prior_causal-1):

        add(M, mean_memo, Z, LD, n_sub, sigma_sq, p0, sorted(start_set[:]), range(bp))

        if allow_dup:
            new_index_snp, index_prob,_ = find_cond_prob_constrained_causal(start_set, nn+2, M, bp)

        else:

            new_index_snp, index_prob,_ = find_cond_prob_constrained_causal_no_dup(start_set, nn+2, M, bp, [])

        if index_prob>threshold:
            start_set.append(new_index_snp)
        else:
            return start_set#sorted(start_set)
    return start_set        #sorted(start_set)



def find_credible_set(LD, M, start_set, bp, ths, prob_ths, allow_dup, options):
    cred_prob = []
    cred_set =  []
    start_set = list(start_set)

    for i, s1 in enumerate(start_set)  :

        ss = start_set[:]
        ss.pop(i)


        # local cred sets
        cr_set = [s1]
        p_set = []

        # posterior cond prob.
        if allow_dup:
            _,_, p = find_cond_prob_constrained_causal(ss, 0, M, bp)
        else:

            _,_, p = find_cond_prob_constrained_causal_no_dup(ss, 0, M, bp, cred_set)

        ind_cred = np.argsort(p)[::-1]

        p_set.append(np.round(p[s1], decimals=3))

        # threshold tracker.
        prob = p[s1]

        for it in ind_cred:

            if prob > ths:
                break
            else:
                if it != s1 and p[it]>prob_ths:

                    if np.min(np.abs(cpu(LD[cr_set, it]).data.numpy()))> options['purity']:
                        cr_set.append(it)
                        p_set.append(np.round(p[it], decimals=3))
                        prob += p[it]

        LLD  = LD[:,cr_set]
        LLD = LLD[cr_set,:]
        LLD =np.abs(cpu(LLD).data.numpy())

        cred_set.append(cr_set)
        cred_prob.append(p_set)
    return cred_set, cred_prob


def abf( z, ld, memo, mean_memo, n_sub, sigma_sq, p0, ind):
    '''
    Aproximate bayes factor calculation.

    Parameters
    ----------
    z : z scores.
    ld : LD Matrix.
    memo : Dynamic programming dict.
    mean_memo : log(exp(constant))
    n_sub : Number of subjects
    sigma_sq : Variance
    p0 : Prior
    ind : indices of causal configurations

    '''
    z = z.unsqueeze(1)
    ind_m  = tuple(sorted(ind[:]))
    cc = gpu(torch.ones(len(z)))
    if len(ind)>0:
        if ind_m in memo:
            return memo[ind_m]

        # Contracted Woodbury (results.tex eq:contract): U is n*diag(sigma^2 c)
        # restricted to |ind| columns and cc is all-ones here, so U carries only
        # |ind| non-zeros. Building it dense as (m_r x m_r) and forming
        # sigma_inv = U inv V dense, only to contract to a scalar, costs
        # 2 m_r^2 |ind| flops for a result obtainable in O(m_r |ind| + |ind|^3).
        # Algebraically identical; float32 results differ in the last bits.
        w              = n_sub * sigma_sq * cc[ind]           # (K,)
        VU             = ld[ind][:, ind] * w.unsqueeze(0)     # (K, K) == V @ U
        zU             = (z[ind].squeeze(-1) * w).unsqueeze(0)  # (1, K) == z^T @ U
        # V LD^-1 z = LD[ind, :] LD^-1 z = z[ind] exactly; see
        # joint_trainer._woodbury_pieces for why no solve is needed.
        VS             = z[ind].reshape(-1, 1)                # (K, 1)
        eyeK           = gpu(torch.eye(len(ind)))
        inv            = torch.inverse(eyeK + VU)
        sigma          = eyeK + VU
        sigma2         = torch.mm(torch.mm(zU, inv), VS)/2

        prior = 1 - p0
        prior[ind] = p0[ind]
        ex = -torch.logdet(sigma)/2 + sigma2 + torch.sum(torch.log(prior)) - mean_memo
        # Was: min(torch.tensor(1e15), torch.exp(min(torch.log(torch.tensor(1e15)), ex)))
        # Python's min() on two tensors does an element-wise comparison, and
        # those literals build CPU 0-dim tensors while `ex` may live on an
        # accelerator. clamp expresses the same ceiling with no cross-device
        # comparison and no host scalar, so it is device-agnostic. Identical
        # numerically: both cap the value at 1e15.
        _CAP = 10**15
        res = torch.clamp(torch.exp(torch.clamp(ex, max=math.log(_CAP))), max=_CAP)


        memo[ind_m] = float(res.detach().cpu().numpy().squeeze())

        return res
    else:
        return

def delete(memo, mean_memo, z, ld, n_sub, sigma_sq, p0, st_Set, search_Set):

        abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, st_Set)

        K = list(st_Set)

        for i in range(len(K)):
            kk = K[:]
            kk.pop(i)
            kk = sorted(kk)
            abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, kk)
        return

def add(memo, mean_memo, z, ld, n_sub, sigma_sq, p0, st_Set, search_set):
    """Score st_Set and every st_Set + {j}, j in search_set, into `memo`.

    Same contract as `add_loop` (the original, kept as the reference): writes
    exactly the keys it would, in the same order, and never overwrites a key
    already present. Instead of one `abf` call per candidate - |search_set|
    sequential sets of ~15 tiny kernels plus a host sync each, which made this
    ~85% of credible-set time and slower on GPU than CPU - every candidate is
    scored at once with a rank-1 Schur complement on the current set A.

    With w = n_sub * sigma_sq, M_A = I + w R_AA (symmetric), a = w z,
    b = z (what abf calls VS: V LD^-1 z = z[ind] exactly, so no solve),
    u_j = w R_Aj, c_j = 1 + w R_jj and G = M_A^-1 [u_j]:

        s_j            = c_j - u_j' G_j                       (Schur complement)
        logdet M_A+j   = logdet M_A + log s_j
        a' M^-1 b      = a_A' M_A^-1 b_A
                         + (a_j - u_j' M_A^-1 a_A)(b_j - u_j' M_A^-1 b_A) / s_j
        log prior      = sum log(1 - p0) + sum_{i in A+j} logit(p0_i)

    O(|A|^2 p) in a handful of batched ops. Computed in float64: the old path
    ran in float32, and I + w R_AA with w ~ 4,500 is badly conditioned for
    near-collinear pairs, so float64 is closer to the exact value, not just
    different from the old one.
    """
    K = sorted(int(i) for i in st_Set)
    cand = [int(i) for i in search_set]
    dev = ld.device
    f64 = torch.float64
    w = float(n_sub) * float(sigma_sq)
    cap = math.log(10 ** 15)

    p0d = p0.reshape(-1).to(f64)
    log1m = torch.log1p(-p0d)
    logit = torch.log(p0d) - log1m
    base = float(log1m.sum()) - float(mean_memo)

    zz = z.reshape(-1).to(f64)
    a = w * zz                                       # z^T U, all variants
    b = zz                                           # V LD^-1 z, all variants
    c = 1.0 + w * torch.diagonal(ld).to(f64)

    k = len(K)
    if k:
        A = torch.tensor(K, device=dev)
        M_A = torch.eye(k, dtype=f64, device=dev) + w * ld[A][:, A].to(f64)
        L = torch.linalg.cholesky(M_A)
        logdet_A = 2.0 * float(torch.log(torch.diagonal(L)).sum())
        alpha = torch.cholesky_solve(a[A].unsqueeze(1), L)        # M_A^-1 a_A
        beta = torch.cholesky_solve(b[A].unsqueeze(1), L)         # M_A^-1 b_A
        q_A = float((a[A].unsqueeze(1) * beta).sum())
        prior_A = float(logit[A].sum())
        ex_A = -0.5 * logdet_A + 0.5 * q_A + base + prior_A
    else:
        logdet_A, q_A, prior_A = 0.0, 0.0, 0.0

    # The current set first, exactly as add_loop's leading abf call. abf
    # returns without storing for an empty set, so neither do we.
    key_A = tuple(K)
    if k and key_A not in memo:
        memo[key_A] = min(math.exp(min(ex_A, cap)), 10 ** 15)

    in_A = set(K)
    new = [j for j in cand if j not in in_A]
    if not new:
        return
    J = torch.tensor(new, device=dev)
    if k:
        U = w * ld[A][:, J].to(f64)                                # (k, n)
        G = torch.cholesky_solve(U, L)                             # M_A^-1 U
        s = c[J] - (U * G).sum(0)
        r_a = a[J] - (U * alpha).sum(0)
        r_b = b[J] - (U * beta).sum(0)
    else:
        s, r_a, r_b = c[J], a[J], b[J]
    ex = (-0.5 * (logdet_A + torch.log(s)) + 0.5 * (q_A + r_a * r_b / s)
          + base + prior_A + logit[J])
    vals = torch.clamp(torch.exp(torch.clamp(ex, max=cap)), max=10 ** 15).tolist()

    # Keys in add_loop's order; a key already present (from training or an
    # earlier sweep) keeps its value, as abf's memo check guarantees.
    for j, v in zip(new, vals):
        key = tuple(sorted(K + [j]))
        if key not in memo:
            memo[key] = v


def add_loop(memo, mean_memo, z, ld, n_sub, sigma_sq, p0, st_Set, search_set):
        """The original one-abf-call-per-candidate `add`. Reference for `add`;
        tests/test_credible_add.py checks the two agree."""

        abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, st_Set)

        K = list(st_Set)
        for i in search_set:
            kk = K[:]
            if i not in K:
                kk.append(i)
            kk = sorted(kk)

            abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, kk)
        return

def change(memo, mean_memo, z, ld, n_sub, sigma_sq, p0, st_Set,search_set):

        abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, st_Set)

        K = list(st_Set)

        for j, k_con in enumerate(K):

            tem_K = K[:]
            tem_K.pop(j)
            for i in search_set:
                kk = tem_K[:]
                if i not in K and i !=k_con:
                    kk.append(i)
                elif i!=k_con:
                    rem_id = kk.index(i)
                    kk.pop(rem_id)
                kk = sorted(kk)

                abf(z, ld, memo, mean_memo, n_sub, sigma_sq, p0, kk)
        return

def calculate_pip(memo,bp):

    pip = np.zeros(bp)
    tot = 0.0
    for k in memo:
        val = float(np.asarray(memo[k]).squeeze())
        tot += val
        for i in k:
            pip[i] += val

    if tot <= 0:
        return pip
    return np.squeeze(pip/tot)



def unique_sets(cred_set, cred_prob):
    D = []
    P = []
    C = []
    for i, xx in enumerate(cred_set):
        ids = np.argsort(xx)[::-1]
        x = np.array(xx)[ids]
        if  list(x) not in D:
            D += [list(x)]
            C += [xx]
            P += [cred_prob[i]]
    return C, P


    x = D

def main(options):
    print('GENERATING CREDIBLE SETS\n')
    ###############################################################################################################################################

    # The caller may hand over the tensors it has already built. The joint
    # trainer has Z, the regularised LD and S in memory when it calls us, so
    # re-deriving them here re-parsed an m_r x m_r TEXT matrix, ran a second
    # eigendecomposition and a second m_r x m_r inverse per region - all O(m^3)
    # or worse, and all duplicates. Identical values, so nothing changes
    # numerically; it is the same objects.
    # `S_t` (LD^-1 z) used to be handed over too; nothing needs it any more
    # (see joint_trainer._woodbury_pieces), so it is ignored if a caller
    # still passes it.
    if options.get('Z_t') is not None:
        Z, LD = options['Z_t'], options['LD_t']
    else:
        Z  = gpu_t(pd.read_table(options['z'],  sep=' ', header=None).to_numpy()[:,1].astype(float))
        # .npy as well as whitespace text; see read_ld in joint_trainer.py for why
        LD = gpu_t(np.load(options['LD']) if str(options['LD']).endswith('.npy')
                   else pd.read_table(options['LD'], sep=' ', header=None).to_numpy())
        LD = regularize_ld(LD)
    bp = len(Z)
    # The learned per-variant prior, when the caller holds it. The joint
    # trainer evaluates its shared prior head to get p_0, scores every
    # TRAINING configuration with it and normalises the memo by it
    # (reformat_memo), so the sweep must score with the SAME p_0. Otherwise
    # the two halves of one memo sit on different scales and calculate_pip
    # normalises them together: measured on UKBB cholesterol ldEUR_08_0045 the
    # gap was 96.09 nats, +2.67 per variant, systematically favouring whatever
    # training produced.
    #
    # Worse, `prior_location` is '' on every path that reaches here -
    # joint_trainer passes it literally, and beatrice_annot/beatrice_joint
    # both default it to '' - so the bare `except` this replaces turned every
    # run into a UNIFORM prior, and the learned annotation prior never reached
    # a single reported PIP. In the 232 of 254 regions where the sweep's
    # configurations hold the posterior mass, the published PIPs were
    # annotation-free.
    if options.get('p0_t') is not None:
        p0 = options['p0_t']
        # Fail fast and say which prior is in force. A 21 h run that silently
        # used the wrong prior is the failure mode this whole fix is about, so
        # the log must record it. reshape rather than assert on the shape:
        # trainer_annot's abf does the same `prior[ind] = p0[ind]` and already
        # works with whatever the prior head returns, so a stricter check here
        # could reject a run that would have been fine.
        if p0.numel() != bp:
            raise ValueError(f"p0_t has {p0.numel()} entries for {bp} variants")
        p0 = p0.reshape(-1)
        _lo, _hi = float(p0.min()), float(p0.max())
        if not (0.0 < _lo and _hi < 1.0):
            raise ValueError(f"p0_t outside (0,1): min {_lo:.3e} max {_hi:.3e}")
        print("\n Prior: the caller's LEARNED per-variant p0 "
              "(min {:.3e}, median {:.3e}, max {:.3e}, uniform would be {:.3e})"
              .format(_lo, float(p0.median()), _hi, 1.0/bp))
    elif options.get('prior_location'):
        # A path was given, so failing to read it is an error. Falling back to
        # uniform here is precisely what hid the bug above for months.
        p0 = gpu_t(pd.read_table(options['prior_location'], sep=' ',
                                 header=None).to_numpy()[:, 1].astype(float))
    else:
        p0 = gpu_t(np.array([1/len(Z)]*len(Z)))
        print("\n Prior: UNIFORM 1/{} - no p0_t and no prior_location. The "
              "learned annotation prior is NOT in use.".format(bp))

    sigma_sq =  gpu_ts(options['sigma_sq'])
    m  = load_object(os.path.join(options['target'],'res'))['memo']
    mean_memo = load_object(os.path.join(options['target'],'res'))['mean_memo']
    # Mass in the memo as the trainer left it, before the sweep below enlarges
    # it. Needed to attribute how much of the completion work this file is
    # already doing on its own.
    _w_raw, _n_raw = float(sum(m.values())), len(m)


    ###############################################################################################################################################
    pip = calculate_pip(m, bp)
    threshold_causal = options['key_thres']
    prior_n_causal   = min(bp,options['n_causal'] )
    n_sub = options['n_sub']
    allow_dup = options['allow_duplicates']
    start_set = cond_stepwise_causal(m, mean_memo, pip, prior_n_causal, threshold_causal, Z, LD, n_sub, sigma_sq, p0, bp, allow_dup)

    ################################################################################################################################################

    for ij, ji in enumerate(start_set):
        ss = start_set[:]
        ss.pop(ij)
        add(m, mean_memo, Z, LD, n_sub, sigma_sq, p0, ss, range(bp))

    # --- complete the sum HERE, where it still reaches pip.csv --------------
    # joint_trainer runs completion before saving `res`, but the sweep above
    # then enlarges the memo further and `pip` is recomputed below, so anything
    # the trainer found is only a starting point. Probe 4465 measured what a
    # pass at THIS point adds to the swept memo: 0.42 of the final mass in one
    # region (and 0.006 in another - it is highly region-dependent), at ~6s per
    # region for width=512. Since everything downstream reads pip.csv
    # (wrapper_fb_joint.R:72,:234) and never res['pip'], this is the only
    # placement at which completing the sum changes a reported number.
    #
    # Note each pass stops by EXHAUSTING its neighbourhood (last_gain=0.0 in
    # every row of 4465), not by reaching `tol`, so widening the window - not
    # raising the round cap - is what recovers more.
    _ctol = float(options.get('posterior_completion', 0) or 0)
    if _ctol > 0:
        from scripts.joint_trainer import complete_posterior   # lazy: cycle
        complete_posterior(m, mean_memo, Z, LD, n_sub, sigma_sq, p0, bp,
                           n_seed=int(options.get('completion_seeds', 8)),
                           width=int(options.get('completion_width', 32)),
                           max_rounds=int(options.get('completion_rounds', 4)),
                           tol=_ctol)

    #########################################################################################################################################################
    # PIPs are computed and written BEFORE the credible-set search, for two
    # reasons. (1) find_credible_set can fail - at a large sparse_concrete it
    # overflowed - and the PIPs are the expensive part to recompute, so losing
    # them to a crash in machinery the caller may not even want is wrong.
    # (2) It keeps pip.csv holding the same quantity whether or not sets are
    # built. Set `options['skip_cred_sets']` to stop here.
    # --- DIAGNOSTIC: how complete is the sum pip.csv is written from? -------
    # Everything downstream reads THIS pip.csv, not res['pip']
    # (wrapper_fb_joint.R:72,:234), and the sweep above - cond_stepwise_causal
    # plus add - has already enlarged `m` using the same add/delete/change
    # moves (:241-290) that joint_trainer.complete_posterior uses. So the
    # quantity that bounds the REPORTED PIPs' error is the mass still missing
    # HERE, not the mass the raw sampler memo was missing.
    #
    # Measured on a COPY: altering `m` would change the pip.csv this number is
    # reported for. Written to the path in FB_COMPLETION_LOG because the
    # wrapper captures python's stdout and discards it on success
    # (wrapper_fb_joint.R:219-228) and then deletes the per-region target dir,
    # so neither stdout nor a file in `target` survives.
    _diag = os.environ.get('FB_COMPLETION_LOG', '')
    if _diag:
        try:
            # Lazy: joint_trainer imports THIS module (:54), so a top-level
            # import here would be circular.
            import time as _time
            from scripts.joint_trainer import complete_posterior
            _w_sweep = float(sum(m.values()))
            sweep_gain = ((_w_sweep - _w_raw) / _w_sweep) if _w_sweep > 0 else 0.0
            # `width` restricts add/swap to the top-`width` variants by PIP, so
            # it sets the SIZE OF THE NEIGHBOURHOOD, and the 4421 probe showed
            # that is the binding constraint, not max_rounds: completion
            # reported last_gain=0 (neighbourhood exhausted) while ~0.5 of the
            # mass was still missing. Sweeping width measures how far delta can
            # actually be driven, and what it costs, in ONE run.
            _seeds = int(os.environ.get('FB_DIAG_SEEDS', 8))
            _rounds = int(os.environ.get('FB_DIAG_ROUNDS', 4))
            _widths = [int(w) for w in
                       os.environ.get('FB_DIAG_WIDTHS', '32,128').split(',')
                       if w.strip()]
            with open(_diag, 'a') as fh:
                for _w in _widths:
                    probe = dict(m)
                    _t0 = _time.time()
                    hist = complete_posterior(probe, mean_memo, Z, LD,
                                              n_sub, sigma_sq, p0, bp,
                                              n_seed=_seeds, width=_w,
                                              max_rounds=_rounds, tol=1e-4)
                    _secs = _time.time() - _t0
                    _w_done = float(sum(probe.values()))
                    # NOT a residual. This is the mass this pass RECOVERED as a
                    # fraction of the new total, so it RISES with width (0.165
                    # -> 0.234 -> 0.252 in probe 4465) and cannot bound what is
                    # still missing. Read it as a LOWER bound on how incomplete
                    # the swept memo was: 1 - recovered is the share of the
                    # found mass the sweep already held.
                    recovered = (((_w_done - _w_sweep) / _w_done)
                                 if _w_done > 0 else 0.0)
                    fh.write("target=%s width=%d seeds=%d configs raw=%d "
                             "sweep=%d completed=%d sweep_gain=%.6f "
                             "mass_recovered=%.6f rounds=%d last_gain=%.3e "
                             "secs=%.1f\n"
                             % (os.path.basename(options['target']), _w,
                                _seeds, _n_raw, len(m), len(probe),
                                sweep_gain, recovered, len(hist),
                                hist[-1]['mass_gained'] if hist
                                else float('nan'), _secs))
                    fh.flush()
        except Exception as ex:
            with open(_diag, 'a') as fh:
                fh.write("target=%s DIAGNOSTIC FAILED: %s: %s\n"
                         % (os.path.basename(options['target']),
                            type(ex).__name__, str(ex)[:200]))

    pip = calculate_pip(m, bp)

    # --- DIAGNOSTIC: the weighted configuration-SIZE distribution -----------
    # sum_j PIP_j = sum_g w(g)|g| / sum_g w(g) = E[|gamma| | gamma in M]. So the
    # number of variants that CAN carry a high PIP is set by how large the
    # configurations in M are, and nothing else. M is dominated by the trainer's
    # Concrete draws, whose size is
    #     |gamma| = #{j in top-`sparse_concrete` : c_j > eps},  eps = `gamma`
    # (joint_trainer.py:141-144, :395). That makes `gamma` - not `sigma_sq` and
    # not sum(p0) - the knob that sets realised mass, and therefore the FDR@0.95
    # floor. Both of the alternatives were measured on a real 1000G locus
    # (600 variants, 170 kb, 463 pairs at |r|>0.99) against this same abf/add/
    # calculate_pip path: prior_mass 0.5->5 moved sum(PIP) from 1.01 to 1.08 at
    # |z|=3 and from 1.05 to 1.38 at |z|=8 with ZERO false positives at 0.95,
    # and sigma_sq over kappa=10..450 never made |gamma|>1 win when z is drawn
    # consistently with the LD. Neither can produce the 11.8 observed at S=1.
    #
    # E|g| below is computed independently of `pip` and must EQUAL sum(pip); a
    # mismatch means the two disagree about the same memo, so it is a check as
    # well as a measurement. O(|M|), no model evaluations.
    _slog = os.environ.get('FB_SIZE_LOG', '')
    if _slog:
        try:
            _tot, _by = 0.0, {}
            for _k, _v in m.items():
                _w = float(np.asarray(_v).squeeze())
                _tot += _w
                _by[len(_k)] = _by.get(len(_k), 0.0) + _w
            _ek = (sum(k * w for k, w in _by.items()) / _tot) if _tot > 0 else float('nan')
            _top = sorted(_by.items(), key=lambda kv: -kv[1])[:6]
            # The PRIOR's admission cost. Adding variant j to a configuration
            # changes the prior term by log(p0_j/(1-p0_j)); the likelihood pays
            # about 0.5*z_c^2 and the logdet about 0.5*log(1+n*sigma^2). So
            # `cost_med` is what a variant must beat to be worth including, and
            # when it approaches 0 extra variants are FREE and configurations
            # grow until they hit a cap (n_caus / sparse_concrete).
            _p0n = cpu(p0).data.numpy().reshape(-1)
            _pmed, _pmax = float(np.median(_p0n)), float(_p0n.max())
            _cost = lambda q: float(np.log(q / (1 - q))) if 0 < q < 1 else float('nan')
            with open(_slog, 'a') as fh:
                fh.write("target=%s configs=%d sum_pip=%.4f E_size=%.4f "
                         "mass_on_size1=%.4f top_sizes=%s "
                         "p0_sum=%.4f p0_med=%.3e p0_max=%.3e "
                         "cost_med=%.2f cost_max=%.2f\n"
                         % (os.path.basename(options['target']), len(m),
                            float(np.sum(pip)), _ek,
                            (_by.get(1, 0.0) / _tot) if _tot > 0 else float('nan'),
                            ";".join("%d:%.3f" % (k, w / _tot) for k, w in _top),
                            float(_p0n.sum()), _pmed, _pmax,
                            _cost(_pmed), _cost(_pmax)))
        except Exception as ex:
            with open(_slog, 'a') as fh:
                fh.write("target=%s SIZE DIAGNOSTIC FAILED: %s: %s\n"
                         % (os.path.basename(options['target']),
                            type(ex).__name__, str(ex)[:200]))

    df = pd.DataFrame({'variant_index': list(range(bp)), 'pip': pip,
                       'variant_names': options['names']})
    df.to_csv(os.path.join(options['target'], 'pip.csv'), index=False)
    if options.get('skip_cred_sets', False):
        return

    ths = options['coverage_ths']
    prob_ths = options['selection_prob']
    cred_set, cred_prob = find_credible_set(LD, m, start_set, bp, ths, prob_ths, allow_dup, options)

    cred_str = []
    for item in cred_set:
        s = ''
        for ii in item:
            s += str(ii) + ' '
        cred_str.append(s[:-1])

    cred_p = []
    for item in cred_prob:
        s = ''
        for ii in item:
            s += str(ii) + ' '
        cred_p.append(s)


    cred_set, cred_prob = unique_sets(cred_set, cred_prob)
    f = open(os.path.join(options['target'],'credible_set.txt'),'w')
    f.write('\n'.join(cred_str))
    f.close()


    f = open(os.path.join(options['target'],'conditional_credible_variants_probability.txt'),'w')
    f.write('\n'.join(cred_p))
    f.close()

    C= [np.zeros(3)]
    for i in range(len(cred_set)):
        C.append(np.random.rand(3))
    c =[C[0] for i in range(bp)]
    for ii, i in enumerate(cred_set):
        for j in i:
            c[j] = C[ii+1]

    plt.scatter(range(bp), pip, c=c)
    plt.xlabel('variants')
    plt.ylabel('PIP')
    plt.savefig(os.path.join(options['target'],'credible_set.pdf'))
    plt.close()
