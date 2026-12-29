"""Phase 2 comprehensive unit tests for SF-JEPA (DCT/IDCT, gradients, anti-leakage, ONNX & TensorRT ops)."""

from __future__ import annotations

from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from experiments.sf_jepa.dct2d import GRID_H, GRID_W, SpatialDCT2D, fill_invalid_smooth, make_dct_matrix
from experiments.sf_jepa.dataset_cache import verify_split_isolation
from experiments.sf_jepa.models import BEVInferenceWrapper, SFJEPAModel

# Standard TensorRT 8.6 / 10.x ONNX opset-17 supported operator whitelist
TRT_SUPPORTED_OPS = {
    "Add", "Cast", "Clip", "Concat", "Constant", "ConstantOfShape", "Conv", "Cos",
    "Div", "Erf", "Expand", "Flatten", "Gather", "Gemm", "GridSample", "Identity",
    "InstanceNormalization", "LayerNormalization", "Less", "Greater", "Equal",
    "MatMul", "MaxPool", "AveragePool", "Mod", "Mul", "Neg", "Pad", "Pow",
    "ReduceMean", "ReduceSum", "ReduceMax", "Relu", "Reshape", "Resize", "Shape",
    "Sigmoid", "Sin", "Slice", "Split", "Sqrt", "Squeeze", "Sub", "Tanh",
    "Transpose", "Unsqueeze", "Where",
}


def test_dct_orthonormality_and_exact_invertibility():
    for n in (GRID_H, GRID_W):
        d = make_dct_matrix(n, dtype=torch.float64)
        eye = torch.eye(n, dtype=torch.float64)
        assert torch.allclose(d @ d.t(), eye, atol=1e-12, rtol=0)
        assert torch.allclose(d.t() @ d, eye, atol=1e-12, rtol=0)

    dct = SpatialDCT2D(GRID_H, GRID_W)
    assert int((dct.low_mask + dct.mid_mask + dct.high_mask).sum().item()) == GRID_H * GRID_W
    assert torch.all((dct.low_mask + dct.mid_mask + dct.high_mask) == 1.0)

    torch.manual_seed(42)
    x = torch.randn(4, 8, GRID_H, GRID_W, dtype=torch.float32)
    c = dct.dct2d(x)
    x_rec = dct.idct2d(c)
    max_err = float((x - x_rec).abs().max().item())
    assert max_err < 1e-5, f"DCT->IDCT round-trip max error {max_err} >= 1e-5"

    # Parseval energy conservation check for orthonormal 2D DCT-II
    assert torch.allclose(x.square().sum(dim=(-2, -1)), c.square().sum(dim=(-2, -1)), rtol=1e-4, atol=1e-4)


def test_dct_strictly_spatial_never_mixes_time():
    dct = SpatialDCT2D(GRID_H, GRID_W)
    x1 = torch.randn(2, 8, GRID_H, GRID_W)
    x2 = x1.clone()
    x2[:, 5] += 10.0 * torch.randn(2, GRID_H, GRID_W)

    c1 = dct.dct2d(x1)
    c2 = dct.dct2d(x2)
    for t in range(8):
        if t == 5:
            assert not torch.allclose(c1[:, t], c2[:, t])
        else:
            assert torch.equal(c1[:, t], c2[:, t]), f"Frame {t} was polluted by frame 5!"


def test_invalid_smooth_fill_avoids_zero_fill_cliff():
    dct = SpatialDCT2D(GRID_H, GRID_W)
    # Uniform flat floor at -0.78 m with half the map marked invalid
    gt = torch.full((2, GRID_H, GRID_W), -0.78)
    valid = torch.ones((2, GRID_H, GRID_W), dtype=torch.bool)
    valid[:, :, 12:] = False
    gt_corrupted = torch.where(valid, gt, 0.0)  # naive zero-fill creates +0.78 m cliff!

    filled = fill_invalid_smooth(gt, valid)
    # Valid region untouched; invalid region extrapolated to -0.78 m -> zero high-frequency energy!
    assert torch.allclose(filled[valid], gt[valid], atol=0.0, rtol=0.0)
    assert torch.allclose(filled, torch.full_like(filled, -0.78), atol=1e-5)

    hf_naive = float((dct.dct2d(gt_corrupted).square() * dct.high_mask).sum().item())
    hf_smooth = float((dct.dct2d(filled).square() * dct.high_mask).sum().item())
    assert hf_naive > 1.0
    assert hf_smooth < 1e-9, f"Smooth fill created fake high-frequency energy {hf_smooth}"


def test_valid_isolated_frequency_loss_ignores_invalid_predictions():
    model = SFJEPAModel(variant="SF2")
    gt = torch.full((2, 4, GRID_H, GRID_W), -0.65)
    valid = torch.ones((2, 4, GRID_H, GRID_W), dtype=torch.bool)
    valid[..., :5] = False
    gt_filled = fill_invalid_smooth(gt, valid)

    pred1 = gt.clone() + 0.05 * torch.randn_like(gt)
    pred2 = pred1.clone()
    pred2[~valid] += 99.0  # Huge change on ~valid cells must produce 0.0 change in L_freq_recon!

    l1, _ = model.compute_frequency_recon_loss(pred1, gt_filled, valid)
    l2, _ = model.compute_frequency_recon_loss(pred2, gt_filled, valid)
    assert torch.allclose(l1, l2, atol=0.0, rtol=0.0)


def test_sf3_zero_init_migration_and_nonzero_gradients():
    torch.manual_seed(7)
    sf0 = SFJEPAModel(variant="SF0").eval()
    sf3 = SFJEPAModel(variant="SF3").eval()
    # Copy shared encoder & refiner weights from SF0 -> SF3
    sf3.encoder.load_state_dict(sf0.encoder.state_dict())
    sf3.refiner.load_state_dict(sf0.refiner.state_dict())

    bev = torch.randn(2, 8, 2, GRID_H, GRID_W)
    bev[:, :, 1] = (bev[:, :, 1] > 0).float()
    state = torch.randn(2, 8, 99)

    with torch.no_grad():
        h0, s0 = sf0(bev, state)
        h3, s3 = sf3(bev, state)
    # At initialization, C_residual == 0 -> H_final == H_spatial identically!
    assert torch.allclose(h0, h3, atol=1e-7, rtol=0.0)
    assert torch.allclose(s0, s3, atol=1e-7, rtol=0.0)

    # Step 0 backward: verify frequency branch gets strictly non-zero gradient immediately!
    sf3.train()
    opt = torch.optim.AdamW(sf3.parameters(), lr=3e-4)
    gt = torch.randn(2, 8, GRID_H, GRID_W).clamp(-1.2, 0.3)
    valid = torch.ones(2, 8, GRID_H, GRID_W, dtype=torch.bool)

    loss, comps = sf3.loss(bev, state, gt, valid, return_components=True)
    assert torch.isfinite(loss)
    loss.backward()

    # EMA target encoders MUST have zero/None gradients (stop-gradient)
    for p in sf3.target_encoder.parameters():
        assert p.grad is None
    for p in sf3.freq_target_encoder.parameters():
        assert p.grad is None

    # Online frequency modules MUST receive strictly non-zero gradients on Step 0!
    res_grad = sum(p.grad.norm().item() for p in sf3.freq_residual_head.parameters() if p.grad is not None)
    fus_grad = sum(p.grad.norm().item() for p in sf3.freq_context_fusion.parameters() if p.grad is not None)
    enc_grad = sum(p.grad.norm().item() for p in sf3.freq_encoder.parameters() if p.grad is not None)
    pred_grad = sum(p.grad.norm().item() for p in sf3.freq_predictor.parameters() if p.grad is not None)
    assert res_grad > 1e-5, f"freq_residual_head step-0 grad is zero: {res_grad}"
    assert fus_grad > 1e-5, f"freq_context_fusion step-0 grad is zero: {fus_grad}"
    assert enc_grad > 1e-5, f"freq_encoder step-0 grad is zero: {enc_grad}"
    assert pred_grad > 1e-5, f"freq_predictor step-0 grad is zero: {pred_grad}"

    # After 1 optimizer step, C_residual != 0 so Gate ALSO receives non-zero gradient on Step 1!
    before_tgt = next(sf3.freq_target_encoder.parameters()).clone()
    opt.step()
    sf3.update_ema()
    after_tgt = next(sf3.freq_target_encoder.parameters())
    assert not torch.equal(before_tgt, after_tgt), "EMA update did not update freq_target_encoder!"

    opt.zero_grad(set_to_none=True)
    loss2, comps2 = sf3.loss(bev, state, gt, valid, return_components=True)
    loss2.backward()
    gate_grad = sum(p.grad.norm().item() for p in sf3.gate_head.parameters() if p.grad is not None)
    assert gate_grad > 1e-6, f"gate_head step-1 grad is zero: {gate_grad}"
    assert float(comps2["residual_abs_cm"].item()) > 0.0


def test_temporal_causality_and_no_gt_leakage():
    """Ensure online inference cannot access GT or future frames t > k."""
    for variant in ("SF0", "SF3"):
        model = SFJEPAModel(variant=variant).eval()
        bev1 = torch.randn(2, 8, 2, GRID_H, GRID_W)
        bev1[:, :, 1] = (bev1[:, :, 1] > 0).float()
        state1 = torch.randn(2, 8, 99)

        bev2 = bev1.clone()
        state2 = state1.clone()
        # Corrupt future frames t = 4..7 massively
        bev2[:, 4:] = torch.randn_like(bev2[:, 4:]) * 50.0
        state2[:, 4:] = torch.randn_like(state2[:, 4:]) * 50.0

        with torch.no_grad():
            h1, s1 = model(bev1, state1, last_only=False)
            h2, s2 = model(bev2, state2, last_only=False)

        # Predictions at frames t = 0..3 MUST be bit-for-bit identical (causal SRU, no future leakage)
        assert torch.allclose(h1[:, :4], h2[:, :4], atol=1e-6, rtol=0.0)
        assert torch.allclose(s1[:, :4], s2[:, :4], atol=1e-6, rtol=0.0)


def test_dataset_split_isolation():
    info = verify_split_isolation()
    assert info["train_runs"] == 18
    assert info["val_runs"] == 9
    assert info["test_runs"] > 40


@pytest.mark.parametrize(
    "variant",
    [
        "SF0_NoJEPA",
        "SF0",
        "SF1",
        "SF2",
        "SF_FreqOnly",
        "SF3_NoJEPA",
        "SF3_SpJEPA",
        "SF3",
        "SF_OrthoWiener_NoJEPA",
        "SF_OrthoWiener",
    ],
)
def test_onnx_export_parity_and_tensorrt_op_compatibility(variant: str):
    torch.manual_seed(11)
    model = SFJEPAModel(variant=variant).eval()
    # Perturb dual-domain / ortho-wiener / freq-only head slightly so non-zero spectral path is actively exercised in ONNX!
    if model.is_dual_domain or model.is_ortho_wiener:
        with torch.no_grad():
            model.freq_residual_head[-1].weight.normal_(0.0, 0.05)
    elif model.is_freq_only:
        with torch.no_grad():
            model.freq_full_head[-1].weight.normal_(0.0, 0.05)

    wrapper = BEVInferenceWrapper(model).eval()
    for forbidden in ("target_encoder", "predictor", "freq_target_encoder", "freq_predictor", "sigreg"):
        assert not hasattr(wrapper.model, forbidden), f"Training-only {forbidden} leaked into inference wrapper!"

    sample_coarse = torch.randn(1, 8, 2, GRID_H, GRID_W)
    sample_coarse[:, :, 1] = (sample_coarse[:, :, 1] > 0).float()
    sample_hist = torch.randn(1, 8, 99)

    with tempfile.TemporaryDirectory() as tmp:
        onnx_path = Path(tmp) / f"bev_sru_{variant}.onnx"
        torch.onnx.export(
            wrapper,
            (sample_coarse, sample_hist),
            str(onnx_path),
            input_names=["coarse", "history"],
            output_names=["height", "support"],
            opset_version=17,
            dynamo=False,
        )
        onnx.checker.check_model(str(onnx_path))
        graph = onnx.load(str(onnx_path)).graph

        # Verify exact drop-in I/O names & static shapes matching server bev_sru.onnx
        in_specs = [(i.name, [d.dim_value for d in i.type.tensor_type.shape.dim]) for i in graph.input]
        out_specs = [(o.name, [d.dim_value for d in o.type.tensor_type.shape.dim]) for o in graph.output]
        assert in_specs == [("coarse", [1, 8, 2, 21, 23]), ("history", [1, 8, 99])]
        assert out_specs == [("height", [1, 21, 23]), ("support", [1, 21, 23])]

        # Verify TensorRT op whitelist (no FFT, RFFT, Complex, Loop, or unsupported custom ops)
        ops = {n.op_type for n in graph.node}
        unsupported = ops - TRT_SUPPORTED_OPS
        assert not unsupported, f"Unsupported TensorRT ops found: {unsupported}"

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])

        max_h_err = 0.0
        max_s_err = 0.0
        for _ in range(16):
            c = torch.randn(1, 8, 2, GRID_H, GRID_W)
            c[:, :, 1] = (c[:, :, 1] > 0).float()
            h = torch.randn(1, 8, 99)
            with torch.no_grad():
                ref_h, ref_s = wrapper(c, h)
            ort_h, ort_s = sess.run(None, {"coarse": c.numpy(), "history": h.numpy()})
            max_h_err = max(max_h_err, float(np.abs(ref_h.numpy() - ort_h).max()))
            max_s_err = max(max_s_err, float(np.abs(ref_s.numpy() - ort_s).max()))

        assert max_h_err < 1e-5, f"{variant} ONNX height parity error {max_h_err}"
        assert max_s_err < 1e-5, f"{variant} ONNX support parity error {max_s_err}"


def test_dc_aclow_separation_and_vectorized_step_metrics():
    from experiments.sf_jepa.metrics import _step_profile_metrics_per_sample

    model = SFJEPAModel(variant="SF3", band_std=(16.0, 0.30, 0.08, 0.03))
    assert float(model.dct_scale[0, 0].item()) == pytest.approx(16.0)
    assert float(model.dct_scale[0, 1].item()) == pytest.approx(0.30)
    assert float(model.dct.residual_prior[0, 0].item()) == 0.0

    # Synthetic 12 cm crisp step vs 3-cell smeared ramp
    gt = torch.full((2, GRID_H, GRID_W), -0.60)
    gt[:, :, 11:] = -0.48
    valid = torch.ones((2, GRID_H, GRID_W), dtype=torch.bool)

    crisp = gt.clone()
    ramp = gt.clone()
    ramp[:, :, 10] = -0.56
    ramp[:, :, 11] = -0.52
    ramp[:, :, 12] = -0.48
    pred = torch.stack((crisp[0], ramp[1]), dim=0)

    prof = _step_profile_metrics_per_sample(pred, gt, valid)
    # Sample 0 (crisp): 100% single-cell jump retention, 5 cm transition width, 0 cm localization error
    assert float((prof["ret_sum"][0] / prof["ret_cnt"][0]).item()) == pytest.approx(100.0)
    assert float((prof["width_sum"][0] / prof["prof_cnt"][0]).item()) == pytest.approx(5.0)
    assert float((prof["loc_err_sum"][0] / prof["prof_cnt"][0]).item()) == pytest.approx(0.0)
    # Sample 1 (smeared ramp): ~33.3% single-cell jump retention, ~15 cm transition width!
    assert float((prof["ret_sum"][1] / prof["ret_cnt"][1]).item()) == pytest.approx(100.0 / 3.0, rel=1e-3)
    assert float((prof["width_sum"][1] / prof["prof_cnt"][1]).item()) == pytest.approx(15.0, rel=1e-3)


def test_nojepa_variants_exact_step0_init_and_zero_jepa_losses():
    from experiments.sf_jepa.metrics import count_inference_params_and_macs

    torch.manual_seed(7)
    sf0_nj = SFJEPAModel(variant="SF0_NoJEPA")
    torch.manual_seed(7)
    sf0 = SFJEPAModel(variant="SF0")
    for (n1, p1), (n2, p2) in zip(sf0_nj.encoder.named_parameters(), sf0.encoder.named_parameters(), strict=True):
        assert n1 == n2 and torch.equal(p1, p2)
    for (n1, p1), (n2, p2) in zip(sf0_nj.refiner.named_parameters(), sf0.refiner.named_parameters(), strict=True):
        assert n1 == n2 and torch.equal(p1, p2)
    assert not hasattr(sf0_nj, "target_encoder")

    torch.manual_seed(7)
    sf3_nj = SFJEPAModel(variant="SF3_NoJEPA")
    torch.manual_seed(7)
    sf3_sp = SFJEPAModel(variant="SF3_SpJEPA")
    torch.manual_seed(7)
    sf3 = SFJEPAModel(variant="SF3")

    for mod_name in ("encoder", "refiner", "freq_encoder", "freq_context_fusion", "freq_residual_head", "gate_head"):
        m_nj = getattr(sf3_nj, mod_name)
        m_sp = getattr(sf3_sp, mod_name)
        m_f = getattr(sf3, mod_name)
        for (_, p1), (_, p2), (_, p3) in zip(
            m_nj.named_parameters(), m_sp.named_parameters(), m_f.named_parameters(), strict=True
        ):
            assert torch.equal(p1, p2) and torch.equal(p2, p3), f"Step-0 weight mismatch in {mod_name}!"

    assert not hasattr(sf3_nj, "target_encoder") and not hasattr(sf3_nj, "freq_target_encoder")
    assert hasattr(sf3_sp, "target_encoder") and not hasattr(sf3_sp, "freq_target_encoder")
    assert hasattr(sf3, "target_encoder") and hasattr(sf3, "freq_target_encoder")

    eff_nj = count_inference_params_and_macs(sf3_nj, torch.device("cpu"))
    eff_sp = count_inference_params_and_macs(sf3_sp, torch.device("cpu"))
    eff_f = count_inference_params_and_macs(sf3, torch.device("cpu"))
    assert eff_nj == eff_sp == eff_f

    bev = torch.randn(2, 8, 2, GRID_H, GRID_W)
    bev[:, :, 1] = (bev[:, :, 1] > 0).float()
    state = torch.randn(2, 8, 99)
    gt = torch.randn(2, 8, GRID_H, GRID_W).clamp(-1.2, 0.3)
    valid = torch.ones(2, 8, GRID_H, GRID_W, dtype=torch.bool)

    for m, exp_sp, exp_fr in ((sf0_nj, False, False), (sf3_nj, False, False), (sf3_sp, True, False), (sf3, True, True)):
        loss, comps = m.loss(bev, state, gt, valid, return_components=True)
        assert torch.isfinite(loss)
        loss.backward()
        m.update_ema()
        assert (float(comps["L_spatial_jepa"].item()) > 0.0) == exp_sp
        assert (float(comps["L_freq_jepa"].item()) > 0.0) == exp_fr

    # Pure Frequency-Only check: NO spatial refiner, NO spatial gate, NO spatial JEPA, capacity ~0.42M
    fo = SFJEPAModel(variant="SF_FreqOnly")
    assert not hasattr(fo, "refiner") and not hasattr(fo, "gate_head") and not hasattr(fo, "target_encoder")
    assert hasattr(fo, "freq_full_head") and hasattr(fo, "freq_target_encoder")
    eff_fo = count_inference_params_and_macs(fo, torch.device("cpu"))
    assert 0.38 <= eff_fo["params_M"] <= 0.45, f"Unexpected SF_FreqOnly param count: {eff_fo['params_M']}M"
    loss_fo, comps_fo = fo.loss(bev, state, gt, valid, return_components=True)
    assert torch.isfinite(loss_fo)
    loss_fo.backward()
    assert float(comps_fo["L_spatial_jepa"].item()) == 0.0
    assert float(comps_fo["L_freq_jepa"].item()) > 0.0
    assert sum(p.grad.norm().item() for p in fo.freq_full_head.parameters() if p.grad is not None) > 1e-5


def test_ortho_wiener_mathematical_properties_and_gradients():
    from experiments.sf_jepa.models import LOG_SIGMA0_SQ
    from experiments.sf_jepa.metrics import count_inference_params_and_macs

    torch.manual_seed(7)
    ow_nj = SFJEPAModel(variant="SF_OrthoWiener_NoJEPA")
    torch.manual_seed(7)
    ow = SFJEPAModel(variant="SF_OrthoWiener")

    # 1. Exact Butterworth partition of unity Phi_L + Phi_H == 1 and strict zero DC Phi_H(0,0) == 0
    assert torch.allclose(ow.dct.butterworth_low + ow.dct.butterworth_high, torch.ones_like(ow.dct.butterworth_low))
    assert float(ow.dct.butterworth_high[0, 0].item()) == 0.0

    # 2. No black-box gate_head MLP; smaller parameter footprint than heuristic SF3
    assert not hasattr(ow, "gate_head")
    eff_ow = count_inference_params_and_macs(ow, torch.device("cpu"))
    eff_sf3 = count_inference_params_and_macs(SFJEPAModel(variant="SF3"), torch.device("cpu"))
    assert eff_ow["params_M"] < eff_sf3["params_M"]

    # 3. Closed-form Wiener Gain algebraic equivalence: sigma^2 / (sigma^2 + sigma_0^2) == sigmoid(s - log(sigma_0^2))
    s = torch.linspace(LOG_SIGMA0_SQ - 5.0, LOG_SIGMA0_SQ + 5.0, 50)
    sigma_sq = s.exp()
    sigma0_sq = torch.tensor(LOG_SIGMA0_SQ).exp()
    wiener_ratio = sigma_sq / (sigma_sq + sigma0_sq)
    wiener_sig = torch.sigmoid(s - LOG_SIGMA0_SQ)
    assert torch.allclose(wiener_ratio, wiener_sig, atol=1e-6)

    # 4. Identical Step-0 online weights between SF_OrthoWiener and SF_OrthoWiener_NoJEPA + non-zero gradients
    for mod_name in ("encoder", "refiner", "freq_encoder", "freq_context_fusion", "freq_residual_head"):
        for (_, p1), (_, p2) in zip(
            getattr(ow_nj, mod_name).named_parameters(), getattr(ow, mod_name).named_parameters(), strict=True
        ):
            assert torch.equal(p1, p2)

    bev = torch.randn(2, 8, 2, GRID_H, GRID_W)
    bev[:, :, 1] = (bev[:, :, 1] > 0).float()
    state = torch.randn(2, 8, 99)
    gt = torch.randn(2, 8, GRID_H, GRID_W).clamp(-1.2, 0.3)
    valid = torch.ones(2, 8, GRID_H, GRID_W, dtype=torch.bool)

    loss, comps = ow.loss(bev, state, gt, valid, return_components=True)
    assert torch.isfinite(loss)
    assert float(comps["L_wiener_var"].item()) >= 0.0
    loss.backward()
    assert sum(p.grad.norm().item() for p in ow.freq_residual_head.parameters() if p.grad is not None) > 1e-5
    # Verify logvar channel (row 1 of refiner.head) gets direct variance NLL gradient even at step 0!
    assert float(ow.refiner.head.weight.grad[1].norm().item()) > 1e-6
