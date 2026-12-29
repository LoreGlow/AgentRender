import pytest
from agentrender.metrics import evaluate_quality, evaluate_quality_tiers, compute_image_metrics
from PIL import Image
import numpy as np


def metrics(**changes):
    return dict(ssim=.999, psnr_db=50, pct_err_gt_20=0, alpha_max_err=0,
                rgba_max_abs_err=0, **changes) if not changes else {
        **metrics(), **changes}


def test_strict_allows_one_code_value_and_rejects_two():
    assert evaluate_quality(metrics(), 'strict')['pass']
    assert evaluate_quality(metrics(rgba_max_abs_err=1), 'strict')['pass']
    assert not evaluate_quality(metrics(rgba_max_abs_err=2), 'strict')['pass']
    assert evaluate_quality(metrics(rgba_max_abs_err=1), 'balanced')['pass']


def test_balanced_rejects_sparse_large_errors_hidden_by_ssim():
    m = metrics(pct_err_gt_20=.0002, rgba_max_abs_err=119)
    assert evaluate_quality(m, 'relaxed')['pass']
    assert not evaluate_quality(m, 'balanced')['pass']


def test_balanced_checks_nonempty_regions():
    m = metrics(regions={'outside_roi': dict(pixels=10, ssim=.98, psnr_db=40, pct_err_gt_20=0),
                         'inside_roi': dict(pixels=0, ssim=None)})
    assert not evaluate_quality(m, 'balanced')['pass']
    assert evaluate_quality(m, 'relaxed')['pass']


@pytest.mark.parametrize('tier', ['strict', 'balanced', 'relaxed'])
def test_missing_quality_cannot_pass(tier):
    assert evaluate_quality({}, tier)['pass'] is None
    assert evaluate_quality({}, tier)['status'] == 'unmeasured'


def test_invalid_tier_and_nonfinite():
    with pytest.raises(ValueError):
        evaluate_quality(metrics(), 'fast')
    assert evaluate_quality(metrics(ssim=float('nan')), 'relaxed')['pass'] is None


def test_real_rgba_difference_includes_alpha(tmp_path):
    a = np.full((16, 16, 4), 128, np.uint8)
    b = a.copy(); b[0, 0, 3] += 1
    pa, pb = tmp_path/'a.png', tmp_path/'b.png'
    Image.fromarray(a).save(pa); Image.fromarray(b).save(pb)
    m = compute_image_metrics(str(pa), str(pb))
    assert m['rgba_max_abs_err'] == 1 and not m['pixel_exact']
    tiers = evaluate_quality_tiers(m)
    assert tiers['strict']['pass']
    assert tiers['balanced']['pass'] and tiers['relaxed']['pass']


@pytest.mark.parametrize("mae,expected", [
    (0, "Tier2_NearLossless"), (0.001, "Tier2_NearLossless"),
    (2.5, "Tier2_NearLossless"), (2.501, "Tier3_HighSpeedAI"), (None, "Tier3_HighSpeedAI"),
])
def test_changed_region_mae_zero_is_valid(mae, expected):
    from agentrender.metrics import classify_quality_tier
    m = metrics(rgba_max_abs_err=2, changed_region=dict(pixels=100, psnr_db=50, ssim=1, mae=mae))
    assert classify_quality_tier(m) == expected
