"""Portage delta-neutre : acheter la crypto, vendre son contrat perpétuel, toucher le funding."""

from __future__ import annotations

COUPON_8H = 0.0001        # 0,01 % toutes les 8 h : la part contractuelle du funding


def coupon_annuel() -> float:
    """Trois règlements par jour, 365 jours."""
    return COUPON_8H * 3 * 365


def rendement_du_jour(spot: float, perpetuel: float, funding: float) -> float:
    """Long spot, court perpétuel : la hausse du marché s'annule, le funding reste."""
    return spot - perpetuel + funding


def exces(funding_8h: float) -> float:
    """Ce que le funding paie au-delà du coupon : la vraie prime à étudier."""
    return funding_8h - COUPON_8H
