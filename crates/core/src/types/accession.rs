//! Canonical Sequence Accession Provenance & Cluster Depth Tier ADTs
//! (`pvault_core::types::accession`).
//!
//! Single source of truth consumed across `pvault-query` (audit homolog tie-band stabilization)
//! and `pvault-audit` (cluster parent-band lookup and shallow-cluster near-exact stabilization;
//! `INV-PR4-TIEBAND-STAB-2`).

/// Closed 1-byte reference accession provenance tier ranking reviewed Swiss-Prot accessions ahead
/// of `TrEMBL` and `UPI` `UniParc` entries (`P0-7`, `INV-PR4-TIEBAND-STAB-2`).
///
/// Discriminants are non-zero (`1..=3`) so `Option<ReferenceAccessionTier>` occupies `1 byte`,
/// ordered with lower discriminant = higher curation priority (`ReviewedSwissProt < TrEmbl < UniParcUpi`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ReferenceAccessionTier {
    ReviewedSwissProt = 1,
    TrEmbl = 2,
    UniParcUpi = 3,
}

const _: () = assert!(core::mem::size_of::<ReferenceAccessionTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ReferenceAccessionTier>>() == 1);

impl ReferenceAccessionTier {
    /// Classifies a vault sequence accession string (`sp|...`, `tr|...`, `UniRef100_...`, or bare
    /// UniProt/UniParc accession) into its canonical provenance tier with zero heap allocations.
    #[inline]
    #[must_use]
    pub fn classify(accession: Option<&str>) -> Self {
        let Some(raw) = accession.map(str::trim).filter(|s| !s.is_empty()) else {
            return Self::UniParcUpi;
        };
        let bare = raw
            .strip_prefix("UniRef100_")
            .or_else(|| raw.strip_prefix("UniRef90_"))
            .or_else(|| raw.strip_prefix("UniRef50_"))
            .unwrap_or(raw);
        if bare.starts_with("UPI") {
            return Self::UniParcUpi;
        }
        if raw.starts_with("sp|") {
            return Self::ReviewedSwissProt;
        }
        if raw.starts_with("tr|") {
            return Self::TrEmbl;
        }
        // Canonical 6-char Swiss-Prot primary accession pattern (`[OPQ][0-9][A-Z0-9]{3}[0-9]` or
        // `[A-NR-Z][0-9][A-Z][A-Z0-9]{2}[0-9]`, e.g. `P00720`, `P0A910`, `Q9Y261`) ranks ahead of
        // 10-char TrEMBL `A0A...` entries.
        let bytes = bare.as_bytes();
        let is_6char_sprot = bytes.len() == 6
            && bytes[0].is_ascii_uppercase()
            && bytes[1].is_ascii_digit()
            && bytes[5].is_ascii_digit()
            && (matches!(bytes[0], b'O' | b'P' | b'Q')
                || (bytes[2].is_ascii_uppercase()
                    && bytes[3..5].iter().all(u8::is_ascii_alphanumeric)));
        if is_6char_sprot {
            Self::ReviewedSwissProt
        } else {
            Self::TrEmbl
        }
    }

    /// Returns `true` iff `self` represents a reviewed Swiss-Prot accession tier.
    #[inline]
    #[must_use]
    pub const fn is_reviewed_swissprot(self) -> bool {
        matches!(self, Self::ReviewedSwissProt)
    }
}

/// Closed 1-byte discrete clade-depth tier ordered monotonically (`Singleton < Shallow2To4 <
/// Moderate5To15 < Deep16Plus`) so tie-band stabilization always ranks deep evolutionary clades
/// strictly ahead of shallow or singleton clusters (`INV-PR4-TIEBAND-STAB-2`).
#[repr(u8)]
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum ClusterDepthTier {
    Singleton = 1,
    Shallow2To4 = 2,
    Moderate5To15 = 3,
    Deep16Plus = 4,
}

const _: () = assert!(core::mem::size_of::<ClusterDepthTier>() == 1);
const _: () = assert!(core::mem::size_of::<Option<ClusterDepthTier>>() == 1);

impl ClusterDepthTier {
    /// Classifies a cluster `member_count` into its discrete depth tier.
    #[inline]
    #[must_use]
    pub const fn from_member_count(member_count: u32) -> Self {
        if member_count >= 16 {
            Self::Deep16Plus
        } else if member_count >= 5 {
            Self::Moderate5To15
        } else if member_count >= 2 {
            Self::Shallow2To4
        } else {
            Self::Singleton
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_accession_tier_classifies_sprot_trembl_and_uniparc() {
        assert_eq!(
            ReferenceAccessionTier::classify(Some("sp|P04637|P53_HUMAN")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_P04637")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_Q9Y261")),
            ReferenceAccessionTier::ReviewedSwissProt
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("tr|A0A2I2Y7Z8|P53_GORGO")),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_A0A2I2Y7Z8")),
            ReferenceAccessionTier::TrEmbl
        );
        assert_eq!(
            ReferenceAccessionTier::classify(Some("UniRef100_UPI0038D25B32")),
            ReferenceAccessionTier::UniParcUpi
        );
        assert_eq!(
            ReferenceAccessionTier::classify(None),
            ReferenceAccessionTier::UniParcUpi
        );
        assert!(ReferenceAccessionTier::ReviewedSwissProt < ReferenceAccessionTier::TrEmbl);
        assert!(ReferenceAccessionTier::TrEmbl < ReferenceAccessionTier::UniParcUpi);
    }

    #[test]
    fn cluster_depth_tier_is_monotonic() {
        assert_eq!(
            ClusterDepthTier::from_member_count(0),
            ClusterDepthTier::Singleton
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(1),
            ClusterDepthTier::Singleton
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(4),
            ClusterDepthTier::Shallow2To4
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(15),
            ClusterDepthTier::Moderate5To15
        );
        assert_eq!(
            ClusterDepthTier::from_member_count(16),
            ClusterDepthTier::Deep16Plus
        );
        assert!(ClusterDepthTier::Singleton < ClusterDepthTier::Shallow2To4);
        assert!(ClusterDepthTier::Shallow2To4 < ClusterDepthTier::Moderate5To15);
        assert!(ClusterDepthTier::Moderate5To15 < ClusterDepthTier::Deep16Plus);
    }
}
