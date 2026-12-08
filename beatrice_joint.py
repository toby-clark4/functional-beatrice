"""
beatrice_joint.py  -  CLI for cross-region JOINT prior training.

Trains ONE shared annotation prior head jointly across ALL regions listed in a
manifest, then writes per-region pip.csv / credible_set.txt into each region's
own target directory. See scripts/joint_trainer.py for the model, the joint
objective, and why regions are weighted equally.

Manifest (--manifest): a tab-separated file, one region per line, columns:
    z <tab> LD <tab> annot <tab> target <tab> N
An optional header line 'z\tLD\tannot\ttarget\tN' is tolerated. `annot` is
REQUIRED for every region (a joint annotation prior needs annotations).

Prior head (--prior_head):
    'lassonet' (default) -> LassoNetPrior, the sparse non-linear prior
    'linear'             -> LinearPrior, a plain logistic map on annotations

Example:
    python beatrice_joint.py --manifest scenario.tsv --N 50000 --prior_head linear \\
        --max_iter 1500 --n_caus 5 --sigma_sq 0.05 --sparse_concrete 50
"""
from absl import app
from absl import flags
import os

FLAGS = flags.FLAGS

# Defaults below (n_caus, sigma_sq, sparse_concrete, prior_regularisation,
# lambda_l1, hierarchy_M) are a tuned configuration: trial 401 of an Optuna
# study on simulated fine-mapping data, chosen from 962 trials as the
# highest-AP configuration among those reaching a defensible posterior-mass
# ratio, with lambda_l1 taken from a later sweep of that penalty alone. Every
# trial ran at max_iter 2000, so the values are optimal for that budget.
#
# They were selected on simulated data with in-sample LD. Treat them as a
# starting point, not as universal - on real data, and especially where the
# locus's likely causal count differs from n_caus, they are worth revisiting.

flags.DEFINE_string('manifest', None, 'TSV of per-region z,LD,annot,target,N (one row per region).')
flags.DEFINE_string('prior_head', 'lassonet', "Shared prior head: 'lassonet' or 'linear'.")
flags.DEFINE_string('save_prior_weights', '', 'Optional path to save the trained shared prior head (.pt).')
flags.DEFINE_integer('N', 50000, 'Default sample size when a manifest row omits N.', lower_bound=0)
flags.DEFINE_integer('MCMC_samples', 1, 'MC integration samples', lower_bound=1)
flags.DEFINE_integer('max_iter', 2000, 'Number of JOINT training iterations.', lower_bound=500)
flags.DEFINE_float('gamma', 0.1, 'Threshold to create the reduced space of binary vectors.')
flags.DEFINE_float('gamma_key', 0.2, 'Threshold for key variants.')
flags.DEFINE_float('gamma_coverage', 0.95, 'Coverage threshold for credible sets.')
flags.DEFINE_float('gamma_selection', 0.05, 'Selection-probability threshold within a credible set.')
flags.DEFINE_float('sigma_sq', 0.0899, 'Variance of causal variants.')
flags.DEFINE_float('temp_lower_bound', 0.01, 'Extent of continuous relaxation.', lower_bound=0.005)
flags.DEFINE_integer('sparse_concrete', 51, 'Non-zero locations of the concrete vector per iteration.', lower_bound=1)
flags.DEFINE_integer('n_caus', 10, 'Prior number of causal variants.', lower_bound=1)
flags.DEFINE_boolean('allow_dup', False, 'Allow duplicate variants across credible sets.')
flags.DEFINE_string('ld_cache', os.environ.get('FB_LD_CACHE', ''),
                    "Directory caching each LD block's regularised matrix, keyed "
                    "by its content (default $FB_LD_CACHE, else off). Skips the "
                    "O(m^3) eigendecomposition for any block already seen, with "
                    "bit-identical results. Expect one float32 matrix per distinct "
                    "block, the size of the .npy LD.")
flags.DEFINE_string('rss_z_rescale', 'null',
                    "Put z on a COMMON residual scale before the ABF sees it: "
                    "'lead' (reference = full-model residual, n-2+max(z^2); "
                    "statistically correct, leaves max|z| unchanged), "
                    "'null' (reference = n-1; EXACTLY susieR's susie_rss "
                    "adjustment, conservative), or 'off' (pre-fix behaviour). "
                    "se_j = 1/sqrt(n-2+z_j^2) exactly, so an estimated se makes "
                    "the RSS model's S signal-dependent and over-disperses the "
                    "conditional residuals; see joint_trainer.rss_rescale_z.")
flags.DEFINE_list('neural_network', '10,200,10', 'Finemapping net hidden dims.')
flags.DEFINE_list('prior_neural_network', '10,200,10', 'LassoNet prior hidden dims.')
flags.DEFINE_float('prior_regularisation', 0.1255, 'L2 regularisation on the prior (p_0).')
flags.DEFINE_float('prior_mass', 0.0,
                   'Anchor each region\'s prior so sum(p_0) equals this. '
                   '1.0 reproduces published BEATRICE, whose prior is the '
                   'constant 1/m (trainer.py:386), so sum(p_0) = 1. '
                   '0 (default) leaves the learned scale unanchored, which '
                   'is the behaviour before this flag existed.')
flags.DEFINE_float('lambda_l1', 0.1223,
                   'L1 penalty for LassoNet skip connections, ignored by the linear head. '
                   'The default is the best value from a sweep of this penalty; below '
                   '~0.06 annotation selection is no better than chance.')
flags.DEFINE_float('hierarchy_M', 10.15, 'LassoNet hierarchy constraint multiplier.')
flags.DEFINE_float('posterior_completion', 0.0,
                   'Finish the partial sum calculate_pip takes. PIPs are '
                   'normalised over the configurations the Concrete sampler '
                   'visited, not over all of them, which biases them UPWARD by '
                   'the omitted posterior mass. This runs add/delete/swap '
                   'neighbourhood moves until a round discovers less than this '
                   'fraction of new mass. 1e-3 is a sensible setting; 0 '
                   '(default) is the behaviour before this flag existed. '
                   'Changes no model, prior or likelihood - only how much of '
                   'the posterior is summed.')
flags.DEFINE_integer('completion_seeds', 8,
                     'Configurations to expand from each completion round, '
                     'heaviest first.')
flags.DEFINE_integer('completion_width', 32,
                     'Restrict add/swap to the top-N variants by current PIP.')
flags.DEFINE_integer('completion_rounds', 4,
                     'Maximum completion rounds before stopping regardless of '
                     'the tolerance.')



def _parse_manifest(path, default_N):
    regions = []
    with open(path) as f:
        for ln in f:
            ln = ln.rstrip('\n')
            if not ln.strip():
                continue
            parts = ln.split('\t')
            if parts[0].strip().lower() == 'z':      # header
                continue
            if len(parts) < 4:
                raise ValueError(f"manifest row needs >=4 cols (z,LD,annot,target[,N]): {ln!r}")
            z, LD, annot, target = parts[0], parts[1], parts[2], parts[3]
            N = int(parts[4]) if len(parts) >= 5 and parts[4].strip() else default_N
            if not annot or annot.lower() in ('none', 'na', ''):
                raise ValueError("beatrice_joint requires annotations for every region; "
                                 f"row has no annot: {ln!r}")
            regions.append(dict(z=z, LD=LD, annot=annot, target=target, N=N))
    return regions


def main(argv):
    import scripts.joint_trainer as joint_trainer
    if FLAGS.prior_head not in ('lassonet', 'linear'):
        raise ValueError(f"--prior_head must be 'lassonet' or 'linear', got {FLAGS.prior_head!r}")
    regions = _parse_manifest(FLAGS.manifest, FLAGS.N)
    for r in regions:
        os.makedirs(r['target'], exist_ok=True)

    options = {
        'regions': regions,
        'prior_head': FLAGS.prior_head,
        'save_prior_weights': FLAGS.save_prior_weights,
        'NN': [int(i) for i in FLAGS.neural_network],
        'prior_neural_network': [int(i) for i in FLAGS.prior_neural_network],
        'MCMC_samples': FLAGS.MCMC_samples,
        'max_iter': FLAGS.max_iter,
        'sigma_sq': FLAGS.sigma_sq,
        'temp_lower_bound': FLAGS.temp_lower_bound,
        'sparse_concrete': FLAGS.sparse_concrete,
        'gamma': FLAGS.gamma,
        'prior_regularisation': FLAGS.prior_regularisation,
        'lambda_l1': FLAGS.lambda_l1,
        'hierarchy_M': FLAGS.hierarchy_M,
        'n_causal': FLAGS.n_caus,
        'prior_mass': FLAGS.prior_mass,
        'posterior_completion': FLAGS.posterior_completion,
        'completion_seeds': FLAGS.completion_seeds,
        'completion_width': FLAGS.completion_width,
        'completion_rounds': FLAGS.completion_rounds,
        'coverage_ths': FLAGS.gamma_coverage,
        'selection_prob': FLAGS.gamma_selection,
        'key_thres': FLAGS.gamma_key,
        'allow_duplicates': FLAGS.allow_dup,
        'rss_z_rescale': FLAGS.rss_z_rescale,
        'ld_cache': FLAGS.ld_cache,
    }
    joint_trainer.run_joint(options)


if __name__ == '__main__':
    flags.mark_flag_as_required('manifest')
    app.run(main)
