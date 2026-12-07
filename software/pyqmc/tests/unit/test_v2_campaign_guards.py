"""Focused configuration guards for the v2 validation campaign."""

import importlib.util
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest


CAMPAIGN = Path(__file__).resolve().parents[4] / "runs" / "template-v2-validation" / "run_v2_campaign.py"


@pytest.fixture(scope="module")
def campaign():
    spec = importlib.util.spec_from_file_location("v2_campaign_guards", CAMPAIGN)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_cusp_triplet_keeps_all_non_cusp_training_controls_identical(campaign):
    c0 = campaign.resolve_case("diamond-ae-rhf-gamma-c0", "pilot")
    cj = campaign.resolve_case("diamond-ae-rhf-gamma-cj", "pilot")
    co = campaign.resolve_case("diamond-ae-rhf-gamma-co", "pilot")

    common = ("system", "mean_field", "all_electron", "env_scale", "freeze", "freeze_staged")
    for field in common:
        assert getattr(c0, field) == getattr(cj, field) == getattr(co, field)
    assert (c0.use_cusp, c0.ion_cusp) == (False, None)
    assert (cj.use_cusp, cj.ion_cusp) == (False, ("C",))
    assert (co.use_cusp, co.ion_cusp) == (True, None)
    assert campaign.resolve_tier_settings(c0, "pilot") == campaign.resolve_tier_settings(cj, "pilot")
    assert campaign.resolve_tier_settings(c0, "production") == campaign.resolve_tier_settings(co, "production")
    assert c0.freeze == ("det",)
    assert c0.freeze_staged == ("nn",)
    assert {key: campaign.TRAINING[key] for key in ("n_shells", "d_one", "d_two", "n_layers")} == {
        "n_shells": 2, "d_one": 128, "d_two": 16, "n_layers": 2}


def test_diamond_initialization_is_atom_centered_and_deterministic(campaign):
    class DiamondCell:
        nelectron = 12

        @staticmethod
        def atom_coords():
            return np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]])

    first = campaign._initial_diamond_coordinates(DiamondCell(), nconf=3, seed=42)
    second = campaign._initial_diamond_coordinates(DiamondCell(), nconf=3, seed=42)
    centers = np.repeat(DiamondCell.atom_coords(), 6, axis=0)
    expected = np.tile(centers, (3, 1, 1)) + np.random.default_rng(42).normal(
        scale=0.5, size=(3, 12, 3))
    assert np.array_equal(first, second)
    assert np.array_equal(first, expected)
    assert first.shape == (3, 12, 3)


def test_case_aware_production_settings(campaign):
    expected = {
        "4h-ae-rhf-gamma": {"nconf": 256, "n_iter": 800, "mcmc_steps": 10},
        "diamond-ae-rhf-gamma-c0": {"nconf": 1024, "n_iter": 600, "mcmc_steps": 20},
        "diamond-ae-uhf-gamma-c0": {"nconf": 512, "n_iter": 1200, "mcmc_steps": 20},
        "diamond-ccecp-rhf-gamma": {"nconf": 512, "n_iter": 1200, "mcmc_steps": 20},
        "diamond-ae-krhf-multik-jastrow": {"nconf": 512, "n_iter": 1600, "mcmc_steps": 10},
    }
    for case_name, controls in expected.items():
        config = campaign.resolve_case(case_name, "production")
        settings = campaign.resolve_tier_settings(config, "production")
        assert {key: settings[key] for key in controls} == controls
    assert campaign.TIERS["smoke"] == {"nconf": 16, "n_iter": 6, "mcmc_steps": 4, "log_every": 1}


def test_run_settings_always_include_case_freeze_controls(campaign):
    c0 = campaign.resolve_case("diamond-ae-rhf-gamma-c0", "pilot")
    multik = campaign.resolve_case("diamond-ae-krhf-multik-jastrow", "pilot")

    c0_settings = campaign.resolve_run_settings(c0, "pilot", reference=False)
    multik_settings = campaign.resolve_run_settings(multik, "pilot", reference=False)
    reference_settings = campaign.resolve_run_settings(c0, "pilot", reference=True)

    assert c0_settings["freeze"] == ("det",)
    assert c0_settings["freeze_staged"] == ("nn",)
    assert multik_settings["freeze"] == ("det", "nn")
    assert multik_settings["freeze_staged"] == ()
    assert reference_settings["freeze"] == ("det",)
    assert reference_settings["freeze_staged"] == ()
    assert reference_settings["lr"] == 0.0


def test_multik_and_ecp_guards_reject_unsupported_combinations(campaign, monkeypatch):
    ecp_multik = replace(campaign.CASES["diamond-ccecp-rhf-gamma"], multi_k=True)
    orbital_cusp_multik = replace(
        campaign.CASES["diamond-ae-krhf-multik-jastrow"], use_cusp=True)
    monkeypatch.setitem(campaign.CASES, "test-ecp-multik", ecp_multik)
    monkeypatch.setitem(campaign.CASES, "test-orbital-cusp-multik", orbital_cusp_multik)

    with pytest.raises(ValueError, match="ECP multi-k"):
        campaign.resolve_case("test-ecp-multik", "smoke")
    with pytest.raises(ValueError, match="Orbital cusp multi-k"):
        campaign.resolve_case("test-orbital-cusp-multik", "smoke")
    multik = campaign.resolve_case("diamond-ae-krhf-multik-jastrow", "production")
    assert multik.all_electron
    assert not multik.use_cusp
    assert multik.ion_cusp == ("C",)


def test_strict_reference_preserves_case_frame_and_ecp_contract(campaign, tmp_path):
    strict = campaign.resolve_case("diamond-ccecp-rhf-gamma", "smoke", reference=True)
    assert strict.env_scale is None
    assert strict.ion_cusp is None
    assert campaign.resolve_case("diamond-ae-rhf-gamma-co", "smoke", reference=True).use_cusp
    run_stub = tmp_path / "RUN.md"
    campaign._write_run_stub(run_stub, {
        "case": {"name": "diamond-ae-rhf-gamma-co"}, "tier": "smoke",
        "reference": True, "reference_description": "strict Slater-only (no Jastrow)", "device": "cpu",
    })
    assert "Reference: `strict Slater-only (no Jastrow)`" in run_stub.read_text()
