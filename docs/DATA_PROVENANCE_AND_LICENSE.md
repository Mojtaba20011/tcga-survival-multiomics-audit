# Data Provenance, Licensing & Resource Budget

## Primary Publications & Source Hub

| Field | Value |
|---|---|
| **Cohort / Release** | TCGA-BRCA (Pan-Cancer Atlas Survival & Subtype + TCGA-BRCA Hub Omics) |
| **Source Repository** | UCSC Xena Public Hubs (`pancanatlas.xenahubs.net` & `tcga.xenahubs.net`) |
| **UCSC Xena Paper** | Goldman MJ et al. *Visualizing and interpreting cancer genomics data via the Xena platform.* *Nature Biotechnology*, 2020 (`PMID 32444850`, `DOI: 10.1038/s41587-020-0546-8`) |
| **Primary PanCancer Atlas Paper** | Hoadley KA et al. *Cell-of-Origin Patterns Dominate the Molecular Classification of 10,000 Tumors from 33 Types of Cancer.* *Cell*, 2018 Apr 5 (`PMID 29625048`, `DOI: 10.1016/j.cell.2018.03.022`) |
| **TCGA-CDR Survival Paper** | Liu J et al. *An Integrated TCGA Pan-Cancer Clinical Data Resource to Drive High-Quality Survival Outcome Analytics.* *Cell*, 2018 Apr 5 (`PMID 29625055`, `DOI: 10.1016/j.cell.2018.02.052`) |
| **Observed Cohort Overlap** | `1,236` BRCA survival rows (`1,097` unique patients); `1,077` primary tumors (`-01`) with mRNA + CNA + Survival/Clinical; **`729` primary tumors (`-01`) with all 3 omics (`mRNA HiSeqV2`, `RPPA_RBN`, `GISTIC2 CNA`) + Survival/Clinical + Subtype** |

> **Source Note:** The earlier cBioPortal S3 tarball (`brca_tcga_pan_can_atlas_2018.tar.gz`) returned HTTP 403 Forbidden during Stage 0 ingestion. All 6 inputs were therefore fetched from the official open-access UCSC Xena Pan-Cancer Atlas and TCGA-BRCA Hubs with verified byte lengths and `SHA-256` checksums locked in `data/raw/manifest_sha256.json`.

> **Endpoint Note:** Following Liu et al. (*Cell* 2018, `PMID 29625055`), progression-free interval (`PFI`) is evaluated alongside overall survival (`OS`) for TCGA-BRCA because of the modest event rate (`OS`: `202/1,236` = `16.34%`; `PFI`: `173/1,236` = `14.00%` across all BRCA rows prior to primary-tumor deduplication and QC exclusions).

## Checksum-Locked Input Files (`data/raw/manifest_sha256.json`)

| File | Bytes | SHA-256 (prefix) | Shape / Scope |
|---|---:|---|---|
| `Survival_SupplementalTable_S1_20171025_xena_sp` | `2,419,504` | `a5e704158bb5...` | `12,591` pan-cancer rows (`1,236` BRCA; `1,097` patients) |
| `TCGASubtype.20170308.tsv.gz` | `45,121` | `fa8f77e8b107...` | `7,734` pan-cancer subtype rows (`Subtype_Selected`: `BRCA.*`) |
| `BRCA_clinicalMatrix.tsv` | `1,698,413` | `39eb3be0fb86...` | `1,247` samples x `194` clinical columns (`1,101` patients) |
| `HiSeqV2.gz` | `64,286,337` | `263bf67245cc...` | `20,530` genes x `1,218` samples (log2 RSEM, `>= 0`) |
| `RPPA_RBN.gz` | `740,774` | `7823a7a37549...` | `131` antibodies x `747` samples (RBN-normalized, signed) |
| `Gistic2_CopyNumber_Gistic2_all_thresholded.by_genes.gz` | `2,364,989` | `c45b1f8ea19c...` | `24,776` genes x `1,080` primary tumors (`-2` to `+2`) |

Total raw download size: `71,555,138` bytes (`~68.24 MiB`).

## Access, License & Resource Budget

- **Access Tier:** Fully open public access via UCSC Xena Hubs. No controlled-access gate (no dbGaP/EGA application required).
- **License / Reuse:** Open-access TCGA Pan-Cancer Atlas processed matrices distributed via UCSC Xena for reproducible research. Retain attribution to the TCGA Research Network, Goldman et al. (2020), Hoadley et al. (2018), and Liu et al. (2018).
- **Git Hygiene:** Raw files (`> 20 MB` combined / `HiSeqV2.gz` = `64.3 MB`) are excluded from Git via `.gitignore` and reproduced deterministically via `src/00_fetch_data.py`.
- **Hardware & RAM Budget:** 16 GB system RAM; target `Peak RAM <= 10.0 GiB`. Stage 0.5 preflight peak RSS: **`0.0934 GiB`**.
