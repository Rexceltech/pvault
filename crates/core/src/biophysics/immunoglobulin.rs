//! Immunoglobulin V-Domain Framework Triad (`Lefranc et al., 2003`), Camelid `VHH` `FR2`
//! Hydrophilic Hallmark Tetrad (`Vu et al., 1997`; `Muyldermans, 2013`), and `IgG` Core-Hinge
//! Disulfide Classifiers (`Vidarsson et al., 2014`; `Liu & May, 2012`)
//! (`pvault_core::biophysics::immunoglobulin`).
//!
//! Single source of truth shared across `pvault-3d` (`SERp` / `PROSS` `VHH` `FR2` hallmark
//! protection) and `pvault-audit` (Ig biology classification, `CDR` span extraction, and `IgG`
//! core-hinge interchain disulfide recognition; `INV-1B-2`, `INV-S3A-VHH-FR2-2`, `RW-3`).

use crate::types::{ConstructPos1, ConstructSpan1, Residue};

/// 0-based offsets from conserved `IMGT` `Trp41` (Kabat `Trp36`) for the 4 camelid `VHH` `FR2`
/// hydrophilic hallmark residues (`IMGT42`/`Kabat37`, `IMGT49`/`Kabat44`, `IMGT50`/`Kabat45`,
/// `IMGT52`/`Kabat47`; `Muyldermans, 2013`; `INV-S3A-VHH-FR2-2`).
pub const VHH_FR2_HALLMARK_OFFSETS: [usize; 4] = [1, 8, 9, 11];

/// V-domain invariant framework triad (`Cys23 .. Trp41 .. Y[YF]C104`, `INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ImgtVTriadCoord {
    pub c1: usize,
    pub w: usize,
    pub y: usize,
}

impl ImgtVTriadCoord {
    /// Returns the inclusive 1-based construct span `[c1 + 1 ..= y + 3]` (`Cys23..=Cys104`).
    #[inline]
    #[must_use]
    pub fn construct_span(self) -> Option<ConstructSpan1> {
        let s1 = u16::try_from(self.c1.checked_add(1)?).ok()?;
        let e1 = u16::try_from(self.y.checked_add(3)?).ok()?;
        ConstructSpan1::from_raw_1based(s1, e1)
    }
}

/// Compact 2-byte summary of strictly non-overlapping `Lefranc et al. (2003)` `IMGT` V-domain
/// framework triads (`[c1..=y+2]`) detected across a polypeptide chain (`INV-1B-2`, `RW-3`).
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub struct ImgtVTriadSummary {
    count: u8,
    flags: u8,
}

const _: () = assert!(core::mem::size_of::<ImgtVTriadSummary>() == 2);

impl ImgtVTriadSummary {
    const FLAG_HEAVY_FR2: u8 = 1 << 0;
    const FLAG_LIGHT_FR2: u8 = 1 << 1;
    const FLAG_VHH_FR2: u8 = 1 << 2;
    const FLAG_NON_VHH_TRIAD: u8 = 1 << 3;

    #[inline]
    #[must_use]
    pub const fn count(self) -> u8 {
        self.count
    }

    #[inline]
    #[must_use]
    pub const fn has_heavy_fr2(self) -> bool {
        (self.flags & Self::FLAG_HEAVY_FR2) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_light_fr2(self) -> bool {
        (self.flags & Self::FLAG_LIGHT_FR2) != 0
    }

    #[inline]
    #[must_use]
    pub const fn has_vhh_fr2_hallmark(self) -> bool {
        (self.flags & Self::FLAG_VHH_FR2) != 0
    }

    #[inline]
    #[must_use]
    pub const fn all_triads_are_vhh(self) -> bool {
        self.count > 0 && (self.flags & Self::FLAG_NON_VHH_TRIAD) == 0
    }
}

/// Returns `true` iff `residues` at `IMGT` `Trp41` (`w`) matches a light-chain `FR2` motif (`W[YF]Q`).
#[inline]
#[must_use]
pub fn matches_imgt_light_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    matches!(
        residues.get(w..),
        Some([Residue::W, Residue::Y | Residue::F, Residue::Q, ..])
    )
}

/// Returns `true` iff `residues` at `IMGT` `Trp41` (`w`) matches a heavy-chain/`VHH`/`IGKV2`
/// `FR2` motif (`W[VFILMY][RKQL]Q`).
#[inline]
#[must_use]
pub fn matches_imgt_heavy_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    matches!(
        residues.get(w..),
        Some([
            Residue::W,
            Residue::V | Residue::F | Residue::I | Residue::L | Residue::M | Residue::Y,
            Residue::R | Residue::K | Residue::Q | Residue::L,
            Residue::Q,
            ..
        ])
    )
}

#[inline]
fn matches_imgt_fr2_trp41(residues: &[Residue], w: usize) -> bool {
    matches_imgt_light_fr2_trp41(residues, w) || matches_imgt_heavy_fr2_trp41(residues, w)
}

/// Returns `true` iff `residues` at `IMGT` `Trp41` (`w`) carries the camelid `VHH` hydrophilic
/// `FR2` hallmark tetrad (`Vu et al. 1997`; `Muyldermans 2013`, *Annu. Rev. Biochem.* 82:775–797):
/// `IMGT42 (w+1) in {F, Y}`, `IMGT49 (w+8) in {E, Q}`, `IMGT50 (w+9) in {R, C}`, and
/// `IMGT52 (w+11) != W` (`>= 3/4` matches including mandatory `IMGT50 in {R, C}`).
#[inline]
#[must_use]
pub fn matches_vhh_fr2_hallmark_tetrad(residues: &[Residue], w: usize) -> bool {
    let Some(win) = residues.get(w..) else {
        return false;
    };
    if win.len() < 12 || !matches_imgt_heavy_fr2_trp41(win, 0) {
        return false;
    }
    let pos42 = matches!(win[1], Residue::F | Residue::Y);
    let pos49 = matches!(win[8], Residue::E | Residue::Q);
    let pos50 = matches!(win[9], Residue::R | Residue::C);
    let pos52 = win[11] != Residue::W;
    let score = u8::from(pos42) + u8::from(pos49) + u8::from(pos50) + u8::from(pos52);
    pos50 && score >= 3
}

#[inline]
fn find_first_imgt_triad_from_c1(residues: &[Residue], c1: usize) -> Option<(usize, usize)> {
    const IMGT_CDR1_MIN_SEP: usize = 11;
    const IMGT_CDR1_MAX_SEP: usize = 18;
    const IMGT_FR2_TO_FR3_MIN_SEP: usize = 45;
    const IMGT_FR2_TO_FR3_MAX_SEP: usize = 70;

    let n = residues.len();
    let w_lo = c1.saturating_add(IMGT_CDR1_MIN_SEP);
    let w_hi = c1
        .saturating_add(IMGT_CDR1_MAX_SEP)
        .min(n.saturating_sub(3));
    if w_lo > w_hi {
        return None;
    }
    for w in w_lo..=w_hi {
        if !matches_imgt_fr2_trp41(residues, w) {
            continue;
        }
        let y_lo = w.saturating_add(IMGT_FR2_TO_FR3_MIN_SEP);
        let y_hi = w
            .saturating_add(IMGT_FR2_TO_FR3_MAX_SEP)
            .min(n.saturating_sub(3));
        if y_lo > y_hi {
            continue;
        }
        for y in y_lo..=y_hi {
            if residues[y] == Residue::Y
                && matches!(residues[y + 1], Residue::Y | Residue::F)
                && residues[y + 2] == Residue::C
            {
                return Some((w, y));
            }
        }
    }
    None
}

/// Zero-allocation streaming visitor over strictly non-overlapping `Lefranc et al. (2003)` `IMGT`
/// V-domain framework triads (`[c1..=y+2]`), advancing past `y + 2` on each match so single-domain
/// dromedary `VHH`s carrying extra `CDR1`–`CDR3` cysteines (e.g. `1MEL`, `Muyldermans 2013`)
/// contribute at most one triad.
pub fn for_each_imgt_v_domain_triad(residues: &[Residue], mut visit: impl FnMut(ImgtVTriadCoord)) {
    const MIN_TRIAD_SPAN: usize = 11 + 45 + 3;
    let n = residues.len();
    if n < MIN_TRIAD_SPAN {
        return;
    }
    let mut c1 = 0usize;
    while c1 + MIN_TRIAD_SPAN <= n {
        if residues[c1] != Residue::C {
            c1 += 1;
            continue;
        }
        if let Some((w, y)) = find_first_imgt_triad_from_c1(residues, c1) {
            visit(ImgtVTriadCoord { c1, w, y });
            c1 = y + 3;
        } else {
            c1 += 1;
        }
    }
}

/// Scans strictly non-overlapping `Lefranc et al. (2003, Dev. Comp. Immunol. 27:55-77)` `IMGT`
/// V-domain framework triads `[c1..=y+2]` across `residues`, advancing past `y + 2` on each match.
#[must_use]
pub fn scan_imgt_v_domain_triad_coords(residues: &[Residue]) -> Vec<ImgtVTriadCoord> {
    let mut coords = Vec::new();
    for_each_imgt_v_domain_triad(residues, |coord| coords.push(coord));
    coords
}

/// Summarizes all non-overlapping `IMGT` V-domain framework triads in `residues` with zero heap
/// allocations (`INV-1B-2`, `RW-3`).
#[must_use]
pub fn scan_imgt_v_domain_triads(residues: &[Residue]) -> ImgtVTriadSummary {
    let mut summary = ImgtVTriadSummary::default();
    for_each_imgt_v_domain_triad(residues, |coord| {
        let w = coord.w;
        summary.count = summary.count.saturating_add(1);
        if matches_imgt_light_fr2_trp41(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_LIGHT_FR2;
        }
        if matches_imgt_heavy_fr2_trp41(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_HEAVY_FR2;
        }
        if matches_vhh_fr2_hallmark_tetrad(residues, w) {
            summary.flags |= ImgtVTriadSummary::FLAG_VHH_FR2;
        } else {
            summary.flags |= ImgtVTriadSummary::FLAG_NON_VHH_TRIAD;
        }
    });
    summary
}

/// `Lefranc et al. (2003, Dev. Comp. Immunol. 27:55-77)` `IMGT` V-domain invariant framework triad:
/// `1st-CYS` (`Cys23`) in `FR1`, `10..=17` intervening `CDR1-IMGT` residues (`w - c1 in 11..=18`,
/// covering full 5–12 aa `CDR1-IMGT` including human `IGKV4-1`), `CONSERVED-TRP` (`Trp41`) in `FR2`
/// (`W[YF]Q` light-chain or `W[VFILMY][RKQL]Q` heavy-chain/`VHH`/`IGKV2`), and `2nd-CYS` (`Cys104`)
/// `45..=70` residues downstream (`y - w in 45..=70`) in `FR3` (`Y[YF]C`) (`INV-1B-2`).
#[must_use]
pub fn has_imgt_v_domain_framework_triad(residues: &[Residue]) -> bool {
    scan_imgt_v_domain_triads(residues).count() > 0
}

/// Builds a residue-level protection mask for all `Ig`-fold-validated camelid `VHH` `FR2`
/// hydrophilic hallmark tetrads (`Muyldermans, 2013`; `Vu et al., 1997`: `IMGT` `Cys23..Trp41..Cys104`
/// triad + `>= 3/4` hallmark tetrad with mandatory `IMGT50 in {R, C}`), allocating nothing (`None`)
/// on non-`VHH` chains (including classical non-`VHH` `Ig` heavy/light chains; `INV-S3A-VHH-FR2-2`).
#[must_use]
pub fn build_camelid_vhh_fr2_protected_mask(residues: &[Residue]) -> Option<Vec<bool>> {
    let mut mask: Option<Vec<bool>> = None;
    for_each_imgt_v_domain_triad(residues, |coord| {
        if matches_vhh_fr2_hallmark_tetrad(residues, coord.w) {
            let m = mask.get_or_insert_with(|| vec![false; residues.len()]);
            for off in VHH_FR2_HALLMARK_OFFSETS {
                m[coord.w + off] = true;
            }
        }
    });
    mask
}

/// Returns `true` iff 1-based position `pos_1based` in `residues` lies inside the `IgG` inter-domain
/// core-hinge window (`38%..=65%` of chain length, between `CH1` and `CH2`/`Fc`) AND participates
/// in a proline-containing `C-x(2)-C` core-hinge `HC`–`HC` disulfide motif (`C-x1-x2-C` with
/// `x1 == P || x2 == P`, covering `IgG1`/`IgG2`/`IgG4`-S228P `CPPC`, wild-type `IgG4` `CPSC`,
/// `IgG3` `CPRC`, and murine `CGPC`/`CKPC`; `Vidarsson et al. 2014`, *Front. Immunol.* 5:520;
/// `Liu & May 2012`, *mAbs* 4:17–23).
#[must_use]
pub fn is_igg_core_hinge_cys(residues: &[Residue], pos_1based: ConstructPos1) -> bool {
    let n = residues.len();
    if n < 350 {
        return false;
    }
    let pos1 = usize::from(pos_1based.get());
    let pos0 = pos1 - 1;
    if pos0 >= n || residues[pos0] != Residue::C {
        return false;
    }
    if pos1.saturating_mul(100) < n.saturating_mul(38)
        || pos1.saturating_mul(100) > n.saturating_mul(65)
    {
        return false;
    }
    let fwd = pos0 + 3 < n
        && residues[pos0 + 3] == Residue::C
        && (residues[pos0 + 1] == Residue::P || residues[pos0 + 2] == Residue::P);
    let bwd = pos0 >= 3
        && residues[pos0 - 3] == Residue::C
        && (residues[pos0 - 2] == Residue::P || residues[pos0 - 1] == Residue::P);
    fwd || bwd
}

/// Returns `true` iff `residues` (`>= 380 aa`) carries a canonical `IgG` proline-containing
/// core-hinge `C-x(2)-C` motif in the inter-domain `CH1`–`CH2` hinge band (`38%..=65%` of length).
#[must_use]
pub fn has_igg_core_hinge_motif(residues: &[Residue]) -> bool {
    let n = residues.len();
    if n < 380 {
        return false;
    }
    let lo0 = n.saturating_mul(38) / 100;
    let hi0 = (n.saturating_mul(65) / 100).min(n.saturating_sub(4));
    for i in lo0..=hi0 {
        if residues[i] == Residue::C
            && residues[i + 3] == Residue::C
            && (residues[i + 1] == Residue::P || residues[i + 2] == Residue::P)
        {
            return true;
        }
    }
    false
}

/// Returns `true` iff `pos_1based` is a cysteine inside a canonical `CPPCP` `IgG` hinge
/// pentapeptide (covering shorter `Fc`+hinge constructs below the `350 aa` full-`IgG` length floor
/// of [`is_igg_core_hinge_cys`]) or matches [`is_igg_core_hinge_cys`].
#[must_use]
pub fn is_cppcp_or_igg_hinge_cys(residues: &[Residue], pos_1based: ConstructPos1) -> bool {
    if is_igg_core_hinge_cys(residues, pos_1based) {
        return true;
    }
    let idx = usize::from(pos_1based.get().saturating_sub(1));
    if residues.get(idx).copied() != Some(Residue::C) {
        return false;
    }
    let is_first_c = residues.get(idx..idx.saturating_add(5))
        == Some(&[Residue::C, Residue::P, Residue::P, Residue::C, Residue::P]);
    let is_second_c = idx >= 3
        && residues.get(idx - 3..idx.saturating_add(2))
            == Some(&[Residue::C, Residue::P, Residue::P, Residue::C, Residue::P]);
    is_first_c || is_second_c
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse_res(seq: &str) -> Vec<Residue> {
        seq.bytes()
            .map(|b| Residue::from_ascii(b).expect("valid residue"))
            .collect()
    }

    const CAMELID_VHH: &str = concat!(
        "QVQLVESGGGLVQAGGSLRLSCAASGRTFSSYAMGWFRQAPGKEREFVAAISWSGGSTYY",
        "ADSVKGRFTISRDNAKNTVYLQMNSLKPEDTAVYYCAADRGSYYSDYWGQGTQVTVSS"
    );
    const DROMEDARY_IMGT50_C_VHH: &str = concat!(
        "QVQLQESGGGSVQAGGSLRLSCAASGYTYSCYCMGWFRQAPGKERECVAAIYTDGSTYY",
        "ADSVKGRFTISQDNAKNTVYLQMNSLKPEDTAMYYCAAGYGCYDYWGQGTQVTVSS"
    );
    const HUMAN_VH: &str = concat!(
        "EVQLVESGGGLVQPGGSLRLSCAASGFNIKDTYIHWVRQAPGKGLEWVARIYPTNGYTRY",
        "ADSVKGRFTISADTSKNTAYLQMNSLRAEDTAVYYCSRWGGDGFYAMDYWGQGTLVTVSS"
    );

    #[test]
    fn camelid_vhh_fr2_protected_mask_validates_imgt_fold_and_tandem_domains() {
        let vhh = parse_res(CAMELID_VHH);
        let coords = scan_imgt_v_domain_triad_coords(&vhh);
        assert_eq!(coords.len(), 1);
        let w = coords[0].w;
        assert_eq!(vhh[w], Residue::W);

        let mask =
            build_camelid_vhh_fr2_protected_mask(&vhh).expect("VHH must produce protection mask");
        for off in VHH_FR2_HALLMARK_OFFSETS {
            assert!(mask[w + off], "VHH hallmark offset {off} must be protected");
        }
        assert!(!mask[w], "Trp41 anchor itself is not in the 4-site tetrad");
        assert!(!mask[w + 7], "K43 outside tetrad remains unprotected");

        // Tandem bivalent VHH protects both FR2 tetrads independently
        let mut tandem = vhh.clone();
        tandem.extend_from_slice(&vhh);
        let tmask = build_camelid_vhh_fr2_protected_mask(&tandem)
            .expect("Tandem VHH must produce protection mask");
        let stride = vhh.len();
        for off in VHH_FR2_HALLMARK_OFFSETS {
            assert!(tmask[w + off]);
            assert!(tmask[stride + w + off]);
        }

        // Dromedary VHH with IMGT50 == Cys (non-canonical FR2 disulfide) must be protected
        let drom = parse_res(DROMEDARY_IMGT50_C_VHH);
        let dmask = build_camelid_vhh_fr2_protected_mask(&drom)
            .expect("Dromedary IMGT50=C VHH must produce protection mask");
        let d_coords = scan_imgt_v_domain_triad_coords(&drom);
        assert_eq!(d_coords.len(), 1);
        for off in VHH_FR2_HALLMARK_OFFSETS {
            assert!(dmask[d_coords[0].w + off]);
        }

        // Classical human VH (WVRQ...GLEW) must NOT trigger VHH hallmark protection
        let human = parse_res(HUMAN_VH);
        assert!(has_imgt_v_domain_framework_triad(&human));
        assert!(build_camelid_vhh_fr2_protected_mask(&human).is_none());

        // Non-Ig bare 22-aa snippet containing WFRQAPGKEREF must NOT trigger protection
        let decoy = parse_res("AASGFWFRQAPGKEREFVAAIS");
        assert!(build_camelid_vhh_fr2_protected_mask(&decoy).is_none());
    }

    #[test]
    fn igg_core_hinge_and_short_fc_cppcp_detection() {
        let mut igg = vec![Residue::A; 440];
        // Place IgG1 CPPC at 0-based indices 220..224 (~50% of chain length)
        igg[220] = Residue::C;
        igg[221] = Residue::P;
        igg[222] = Residue::P;
        igg[223] = Residue::C;
        assert!(has_igg_core_hinge_motif(&igg));
        assert!(is_igg_core_hinge_cys(
            &igg,
            ConstructPos1::try_from_usize(221).expect("pos")
        ));
        assert!(is_igg_core_hinge_cys(
            &igg,
            ConstructPos1::try_from_usize(224).expect("pos")
        ));
        assert!(!is_igg_core_hinge_cys(
            &igg,
            ConstructPos1::try_from_usize(10).expect("pos")
        ));

        // Short Fc+hinge (< 350 aa) triggers is_cppcp_or_igg_hinge_cys on CPPCP
        let short_fc = parse_res("DKTHTCPPCPAPELLGG");
        assert!(!is_igg_core_hinge_cys(
            &short_fc,
            ConstructPos1::try_from_usize(6).expect("pos")
        ));
        assert!(is_cppcp_or_igg_hinge_cys(
            &short_fc,
            ConstructPos1::try_from_usize(6).expect("pos")
        ));
        assert!(is_cppcp_or_igg_hinge_cys(
            &short_fc,
            ConstructPos1::try_from_usize(9).expect("pos")
        ));
    }

    #[test]
    fn fr2_predicates_fail_closed_near_usize_max_without_overflow() {
        let non_empty = parse_res(CAMELID_VHH);
        for slice in [&[][..], non_empty.as_slice()] {
            for w in [
                usize::MAX,
                usize::MAX - 1,
                usize::MAX - 2,
                usize::MAX - 10,
                slice.len(),
            ] {
                assert!(!matches_imgt_light_fr2_trp41(slice, w));
                assert!(!matches_imgt_heavy_fr2_trp41(slice, w));
                assert!(!matches_vhh_fr2_hallmark_tetrad(slice, w));
            }
        }
    }
}
