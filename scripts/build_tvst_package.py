"""Build the complete TVST (Translational Vision Science & Technology) submission package.

Generates:
1. ``local_deliverables/tvst_submission/Figures_TIFF_300DPI/Figure{1..4}.tif``
   (RGB, 300x300 DPI, LZW compression; converted from ``figures/*.png``)
2. ``local_deliverables/tvst_submission/Figures_PNG_Preview/Figure{1..4}.png``
3. ``local_deliverables/tvst_submission/TVST_Manuscript_Main.docx``
   (Title page, <250-word 5-part Abstract including Translational Relevance,
   double-spaced 12 pt Times New Roman body with continuous line numbering,
   AMA superscript citations, separated Figure Legends, and editable Tables 1-4;
   no embedded images per Editorial Manager guidelines)
4. ``local_deliverables/tvst_submission/TVST_Supplementary_Material.docx``
   (Supplementary Tables S1-S3 + 27-item TRIPOD+AI Table S4)
5. ``local_deliverables/tvst_submission/TVST_Cover_Letter.md`` & ``.docx``
6. ``local_deliverables/tvst_submission/TVST_Submission_Checklist.md``
"""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile

from PIL import Image

from octvf.paths import (
    FIGURES_DIR,
    MASTER_AUDIT_JSON,
    REPRESENTATIVE_CASES_JSON,
    TVST_DIR,
)

REPO_URL = "https://github.com/bioProGramMer778/glaucoma-oct-central-vf"
MANUSCRIPT_TITLE = (
    "Localizing Central 24-2 Visual Field Defects from Circumpapillary and "
    "Wide-Field OCT RNFL: Evaluation Pitfalls and Spatial Deep Learning"
)
RUNNING_TITLE = "Central 24-2 Localization from Wide-Field OCT RNFL"

FIGURE_FILES = [
    ("Figure1.tif", "Figure1_Cohort_Flow_STARD.png"),
    ("Figure2.tif", "Figure2_FP_Redistribution_and_Progression.png"),
    ("Figure3.tif", "Figure3_CNN_Mechanism_and_MD_Strata.png"),
    ("Figure4.tif", "Figure4_Representative_Cases_Occlusion.png"),
]

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _pct(val: float, digits: int = 2) -> str:
    return f"{val * 100:.{digits}f}%"


def _pp(val: float, digits: int = 2) -> str:
    return f"{val * 100:+.{digits}f}"


def _ci_pp(ci: list[float] | tuple[float, float], digits: int = 2) -> str:
    return f"{ci[0] * 100:+.{digits}f} to {ci[1] * 100:+.{digits}f}"


def _ci_pct(ci: list[float] | tuple[float, float], digits: int = 2) -> str:
    return f"{ci[0] * 100:.{digits}f}% to {ci[1] * 100:.{digits}f}%"


def _ci_dec(ci: list[float] | tuple[float, float], digits: int = 3) -> str:
    return f"{ci[0]:+.{digits}f} to {ci[1]:+.{digits}f}"


def _count_words(text: str) -> int:
    return len(re.findall(r"\S+", text.strip()))


def _para(
    text: str,
    style: str = "Normal",
    bold: bool = False,
    italic: bool = False,
    align: str | None = None,
    space_before: int | None = None,
    space_after: int | None = None,
    font_size_half_pt: int | None = None,
    color: str | None = None,
    keep_next: bool = False,
) -> str:
    ppr = [f'<w:pStyle w:val="{style}"/>']
    if keep_next:
        ppr.append("<w:keepNext/>")
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')
    if space_before is not None or space_after is not None:
        sb = f' w:before="{space_before}"' if space_before is not None else ""
        sa = f' w:after="{space_after}"' if space_after is not None else ""
        ppr.append(f"<w:spacing{sb}{sa}/>")

    rpr = []
    if bold:
        rpr.append("<w:b/>")
    if italic:
        rpr.append("<w:i/>")
    if font_size_half_pt is not None:
        rpr.append(f'<w:sz w:val="{font_size_half_pt}"/><w:szCs w:val="{font_size_half_pt}"/>')
    if color:
        rpr.append(f'<w:color w:val="{color}"/>')
    rpr_xml = f"<w:rPr>{''.join(rpr)}</w:rPr>" if rpr else ""
    return (
        f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>'
        f'<w:r>{rpr_xml}<w:t xml:space="preserve">{escape(text)}</w:t></w:r></w:p>'
    )


def _rich_para(runs: list[tuple[str, str]], style: str = "Normal", align: str | None = None) -> str:
    """Build a paragraph from ``(text, mode)`` tuples: mode in {'plain', 'bold', 'italic', 'sup'}."""
    ppr = [f'<w:pStyle w:val="{style}"/>']
    if align:
        ppr.append(f'<w:jc w:val="{align}"/>')
    chunks = []
    for text, mode in runs:
        if mode == "bold":
            rpr = "<w:rPr><w:b/></w:rPr>"
        elif mode == "italic":
            rpr = "<w:rPr><w:i/></w:rPr>"
        elif mode == "sup":
            rpr = '<w:rPr><w:vertAlign w:val="superscript"/></w:rPr>'
        else:
            rpr = ""
        chunks.append(f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>')
    return f'<w:p><w:pPr>{"".join(ppr)}</w:pPr>{"".join(chunks)}</w:p>'


def _page_break() -> str:
    return '<w:p><w:r><w:br w:type="page"/></w:r></w:p>'


def _three_line_table(headers: list[str], rows: list[list[str]], col_widths: list[int]) -> str:
    total_w = sum(col_widths)
    grid = "".join(f'<w:gridCol w:w="{w}"/>' for w in col_widths)
    tbl_pr = (
        "<w:tblPr>"
        f'<w:tblW w:w="{total_w}" w:type="dxa"/>'
        '<w:tblLayout w:type="fixed"/>'
        "<w:tblBorders>"
        '<w:top w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:bottom w:val="single" w:sz="12" w:space="0" w:color="1E293B"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
        "<w:tblCellMar>"
        '<w:top w:w="70" w:type="dxa"/><w:bottom w:w="70" w:type="dxa"/>'
        '<w:left w:w="75" w:type="dxa"/><w:right w:w="75" w:type="dxa"/>'
        "</w:tblCellMar>"
        "</w:tblPr>"
    )

    def _row(cells: list[str], is_header: bool = False) -> str:
        tr_pr = "<w:trPr><w:cantSplit/>" + ("<w:tblHeader/>" if is_header else "") + "</w:trPr>"
        cell_xml = []
        for idx, text in enumerate(cells):
            w = col_widths[idx]
            tc_pr = [f'<w:tcW w:w="{w}" w:type="dxa"/>', '<w:vAlign w:val="center"/>']
            if is_header:
                tc_pr.append(
                    '<w:tcBorders><w:bottom w:val="single" w:sz="6" w:space="0" w:color="475569"/></w:tcBorders>'
                    '<w:shd w:val="clear" w:color="auto" w:fill="F8FAFC"/>'
                )
            align = "left" if idx == 0 else "center"
            rpr = "<w:rPr><w:b/></w:rPr>" if is_header else ""
            cell_xml.append(
                f"<w:tc><w:tcPr>{''.join(tc_pr)}</w:tcPr>"
                f'<w:p><w:pPr><w:pStyle w:val="TableText"/><w:jc w:val="{align}"/></w:pPr>'
                f'<w:r>{rpr}<w:t xml:space="preserve">{escape(str(text))}</w:t></w:r></w:p></w:tc>'
            )
        return f"<w:tr>{tr_pr}{''.join(cell_xml)}</w:tr>"

    row_xml = [_row(headers, is_header=True)] + [_row(r, is_header=False) for r in rows]
    return f"<w:tbl>{tbl_pr}<w:tblGrid>{grid}</w:tblGrid>{''.join(row_xml)}</w:tbl>"


def _build_tvst_styles_xml(double_spaced: bool = True) -> str:
    line_twips = "480" if double_spaced else "320"
    after_twips = "0" if double_spaced else "120"
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:styles xmlns:w="{W_NS}">
  <w:docDefaults>
    <w:rPrDefault><w:rPr>
      <w:rFonts w:ascii="Times New Roman" w:hAnsi="Times New Roman" w:cs="Times New Roman"/>
      <w:sz w:val="24"/><w:szCs w:val="24"/>
      <w:color w:val="000000"/>
    </w:rPr></w:rPrDefault>
    <w:pPrDefault><w:pPr>
      <w:spacing w:after="{after_twips}" w:line="{line_twips}" w:lineRule="auto"/>
    </w:pPr></w:pPrDefault>
  </w:docDefaults>
  <w:style w:type="paragraph" w:default="1" w:styleId="Normal">
    <w:name w:val="Normal"/>
    <w:pPr><w:spacing w:after="{after_twips}" w:line="{line_twips}" w:lineRule="auto"/></w:pPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading1">
    <w:name w:val="heading 1"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:keepNext/><w:spacing w:before="240" w:after="120" w:line="{line_twips}" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="26"/><w:szCs w:val="26"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Heading2">
    <w:name w:val="heading 2"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:keepNext/><w:spacing w:before="180" w:after="80" w:line="{line_twips}" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:b/><w:i/><w:sz w:val="24"/><w:szCs w:val="24"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="Caption">
    <w:name w:val="caption"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:keepNext/><w:spacing w:before="120" w:after="80" w:line="360" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:b/><w:sz w:val="22"/><w:szCs w:val="22"/></w:rPr>
  </w:style>
  <w:style w:type="paragraph" w:styleId="TableText">
    <w:name w:val="TableText"/>
    <w:basedOn w:val="Normal"/>
    <w:pPr><w:spacing w:before="0" w:after="0" w:line="240" w:lineRule="auto"/></w:pPr>
    <w:rPr><w:sz w:val="18"/><w:szCs w:val="18"/></w:rPr>
  </w:style>
</w:styles>
"""


def _build_footer_xml() -> str:
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<w:ftr xmlns:w="{W_NS}">
  <w:p>
    <w:pPr><w:jc w:val="right"/></w:pPr>
    <w:r><w:fldSimple w:instr=" PAGE "/></w:r>
  </w:p>
</w:ftr>
"""


def _write_docx(out_path: Path, body_xml: str, styles_xml: str, include_line_numbers: bool = False) -> None:
    ln_num = '<w:lnNumType w:countBy="1" w:restart="continuous"/>' if include_line_numbers else ""
    sect_pr = (
        "<w:sectPr>"
        '<w:footerReference w:type="default" r:id="rId2"/>'
        '<w:pgSz w:w="12240" w:h="15840"/>'
        '<w:pgMar w:top="1440" w:right="1440" w:bottom="1440" w:left="1440" w:header="720" w:footer="720" w:gutter="0"/>'
        f"{ln_num}"
        "</w:sectPr>"
    )
    doc_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        f'<w:document xmlns:w="{W_NS}" xmlns:r="{R_NS}">'
        f"<w:body>{body_xml}{sect_pr}</w:body></w:document>"
    )
    content_types = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>
  <Override PartName="/word/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.styles+xml"/>
  <Override PartName="/word/footer1.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.footer+xml"/>
</Types>
"""
    root_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/>
</Relationships>
"""
    doc_rels = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
  <Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>
  <Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/footer" Target="footer1.xml"/>
</Relationships>
"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(out_path, "w", compression=ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types.encode("utf-8"))
        zf.writestr("_rels/.rels", root_rels.encode("utf-8"))
        zf.writestr("word/_rels/document.xml.rels", doc_rels.encode("utf-8"))
        zf.writestr("word/styles.xml", styles_xml.encode("utf-8"))
        zf.writestr("word/footer1.xml", _build_footer_xml().encode("utf-8"))
        zf.writestr("word/document.xml", doc_xml.encode("utf-8"))

    with ZipFile(out_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zf.read(name))


def _export_production_figures() -> list[tuple[str, int, int, int]]:
    tiff_dir = TVST_DIR / "Figures_TIFF_300DPI"
    preview_dir = TVST_DIR / "Figures_PNG_Preview"
    tiff_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    stats = []
    for tiff_name, png_name in FIGURE_FILES:
        src = FIGURES_DIR / png_name
        if not src.exists():
            raise FileNotFoundError(f"Missing figure file: {src}")
        shutil.copy2(src, preview_dir / png_name)
        tiff_out = tiff_dir / tiff_name
        with Image.open(src) as im:
            rgb = im.convert("RGB")
            rgb.save(tiff_out, format="TIFF", compression="tiff_lzw", dpi=(300, 300))
            w, h = rgb.size
        stats.append((tiff_name, w, h, tiff_out.stat().st_size))
    return stats


def _build_main_manuscript(m: dict, cases: dict) -> tuple[int, int]:
    assert m["audit_status"]["all_checks_passed"] is True
    assert len(MANUSCRIPT_TITLE) <= 150

    s1 = m["stage1_pilot"]
    s2 = m["stage2_anatomy"]["primary"]
    s3 = m["stage3_central"]
    s3_iu = m["stage3_indiana"]
    s3_rep = m["stage3_indiana_repeat"]["results"]
    s4 = m["stage4_granularity"]
    s5m = m["stage5_mechanistic"]
    occ = m["stage5_occlusion"]["occlusions"]
    cov = m["stage5_spatial_coverage"]
    r2a = m["stage6_robustness"]["part2a_cnn_robustness_and_platt"]["evaluation_997"]
    r2b_iu = m["stage6_robustness"]["part2b_16sector_cross_device"]["indiana_40"]

    abs_parts = {
        "Purpose": (
            "To test whether circumpapillary and wide-field optical coherence tomography "
            "(OCT) retinal nerve fiber layer (RNFL) thickness improves central 24-2 visual "
            "field (VF) localization under controlled central false-positive (FP) burden."
        ),
        "Methods": (
            f"Using non-overlapping public cohorts, 851 eyes formed a 5-fold development set, "
            f"{s3['eyes']} Harvard-GF eyes ({s3['central_positives']:,} central positives <=12 deg; "
            f"{s3['peripheral_positives']:,} peripheral positives >12 deg) formed the held-out set, "
            f"and {s3_iu['eyes']} Indiana Spectralis eyes ({s3_iu['central_positives']} central positives) "
            "tested cross-device transfer. Positive regions required >=2 adjacent points from a "
            ">=3-point hemifield cluster (total deviation <= -6 dB). Primary endpoint was central "
            "recall at 0.10 central FP/eye via eye-clustered bootstrap; exploratory models evaluated "
            "16/40-sector rings, 2D convolutional neural networks (CNNs; 3 seeds + out-of-fold "
            "Platt scaling), and occlusion controls."
        ),
        "Results": (
            f"At whole-field 0.50 FP/eye, regional calibration gained illusory central recall "
            f"(+17.50 percentage points [pp]) by shifting central FP (+0.220/eye) and losing peripheral "
            f"recall (-21.28 pp). At 0.10 central FP/eye, calibration ({_pct(s3['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}) "
            f"trailed ridge regression ({_pct(s3['models']['raw_td']['central_recall_at_0.10_central_false_areas_per_eye'])}), "
            f"and denser rings added <=0.43 pp (Harvard) or 0.00 pp (Indiana 16-sector, "
            f"{_pct(r2b_iu['models']['sector24_pointwise']['central_recall_at_0.10_central_false_areas_per_eye'])}). "
            f"Conversely, 3-seed 2D CNN ensemble achieved {_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_central_false_areas_per_eye'])} "
            f"({_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_diff'])} pp; central AUC "
            f"{r2a['models']['cnn_ens3']['mean_central_per_zone_auc']:.3f} vs "
            f"{s5m['models']['ring8_pointwise']['mean_central_per_zone_auc']:.3f}), balanced alerts "
            "(upper-nasal 97.6% to 47.7%), improved mild-glaucoma AUC (0.616 vs 0.538), yet "
            "plateaued near 62% within-eye concordance."
        ),
        "Conclusions": (
            "Circumpapillary rings hit an anatomical ceiling across devices, whereas wide-field "
            "2D CNNs extract spatial signal bounded by missing macular imaging."
        ),
        "Translational Relevance": (
            "Controlling central FP burden prevents false screening claims from routine peripapillary "
            "OCT and confirms that macular OCT and 10-2 testing remain essential in early central glaucoma."
        ),
    }
    abstract_word_count = sum(_count_words(f"{k}: {v}") for k, v in abs_parts.items())
    if abstract_word_count >= 250:
        raise ValueError(f"TVST abstract limit violated: {abstract_word_count} >= 250 words")

    intro_paras = [
        [
            ("Glaucomatous neurodegeneration involving the central 10 to 12 degrees of visual fixation disproportionately impairs reading fluency, facial recognition, mobility, and vision-related quality of life even during nominally early disease.", "plain"),
            ("1,2", "sup"),
            (" Clinical structure-function studies demonstrate that conventional 6-degree-spaced 24-2 perimetry contains only four test locations inside the central 8 degrees and frequently misses early macular defects confirmed on denser 10-2 visual field (VF) testing.", "plain"),
            ("3,4", "sup"),
        ],
        [
            ("Neuro-anatomically, retinal ganglion cell (RGC) axons originating in the inferior macular vulnerability zone course arcuately toward the inferotemporal sector of the optic nerve head, whereas papillomacular fibers serving the nasal central region enter more temporally.", "plain"),
            ("5-9", "sup"),
            (" Encouraged by strong cohort-wide global correlations, numerous statistical regression and deep learning pipelines have been proposed to infer pointwise 24-2 sensitivities, Total Deviation (TD), or Pattern Deviation (PD) maps directly from optical coherence tomography (OCT) retinal nerve fiber layer (RNFL) thickness.", "plain"),
            ("10-15", "sup"),
        ],
        [
            ("Translating cohort-level summary accuracy (such as pointwise mean absolute error [MAE] or correlation) into trustworthy single-eye localization of focal central VF defects, however, remains vulnerable to three underappreciated methodological pitfalls. First, global disease severity confounding rewards models that rank overall glaucomatous stage rather than intra-eye spatial topography. Second, under conventional whole-field false-positive (FP) budgets, regional percentile calibration or location priors can shift central score distributions upward -- artificially inflating apparent central sensitivity strictly by migrating false alarms from peripheral quadrants into central quadrants. Third, routine clinical and AI summaries collapse two-dimensional (2D) wide-field RNFL maps onto thin circumpapillary circle scans or 8 to 12 coarse sectors that discard over 70% of mapped pixels, potentially losing pre-peripapillary arcuate geometry.", "plain"),
        ],
        [
            ("To disentangle genuine localized structural signal from evaluation artifacts across multiple centers and OCT devices, we assembled 1,888 quality-controlled (QC) glaucoma eyes from three public cohorts under explicit cross-release duplication auditing. We first executed locked validation analyses assessing severity-matched pair discrimination, equal-capacity Jansonius fiber-bundle projection, and central regional detection at a strict budget of 0.10 central FP regions per eye, alongside external Spectralis circle-scan transfer and repeat-VF reproducibility. We then conducted exploratory mechanistic reanalyses comparing circumpapillary angular ring expansion (16 and 40 features) against a wide-field 2D spatial-preserving convolutional neural network (CNN) evaluated across multiple random seeds, out-of-fold Platt scaling, spatial occlusion probes, and Mean Deviation (MD) severity strata.", "plain"),
        ],
    ]

    methods_sub1 = [
        [
            ("Because all analyses exclusively reused fully de-identified, publicly released multimodal datasets (Harvard-GDP, Harvard-GF, and Indiana University Nerve Fiber Layer Perimetry), institutional review board oversight and written informed consent were obtained by the original dataset custodians in accordance with the Declaration of Helsinki, and secondary analysis required no additional patient recruitment. Source records underwent staged overlap screening and objective OCT QC requiring an identifiable optic-disc center and >=50% valid pixel coverage across all 32 ring subsectors (Table 1; Figure 1).", "plain"),
        ],
        [
            ("From Harvard-GDP (1,000 public records; 443 glaucoma-positive; 225x225 RNFL thickness maps paired with 52-point Humphrey 24-2 TD and MD), 411 glaucoma eyes passed QC (excluding 18 for insufficient ring coverage and 14 for unresolved disc center); all 1,000 source records were additionally retained as the anti-leakage reference pool.", "plain"),
            ("16", "sup"),
            (" From Harvard-GF (200x200 RNFL maps verified by ZIP CRC checksums), the official validation split was permanently withheld because an independent audit established 22 exact image/VF duplicates overlapping with Harvard-GDP.", "plain"),
            ("17,18", "sup"),
            (f" Screening Harvard-GF test (489 glaucoma records) and previously untouched Harvard-GF training (1,083 glaucoma records) for exact 52-point TD matches and demographic-plus-thickness duplicates against all earlier records yielded 0 detected matches. QC retained 440 GF test eyes (excluding 32 ring coverage, 17 disc center; 1,626 positive regions, 522 central) and {s3['eyes']} GF training eyes (excluding 63 ring coverage, 23 disc center; {s3['central_positives']} central positive regions from {s3['central_positive_eyes']} eyes and {s3['peripheral_positives']} peripheral positive regions). Following Stage 2 evaluation, GDP and GF test were merged into a source-stratified 5-fold development cohort (851 eyes; 973 central positives from 420 eyes).", "plain"),
        ],
        [
            (f"External cross-device transfer was evaluated in the Indiana University NFL Perimetry cohort (Heidelberg Spectralis 768-point circumpapillary circle scans paired with 24-2 pointwise TD, PD, and longitudinal repeat VFs).", "plain"),
            ("19", "sup"),
            (f" Requiring adult primary glaucoma/suspect (PWG), one eye per subject, and OCT-VF interval <=90 days yielded {s3_iu['eyes']} eyes (18 same-day; median interval 5 days) with {s3_iu['central_positives']} central TD-positive regions across {s3_iu['central_positive_eyes']} eyes ({s3_iu['TD_PD_regional_agreement']['TD_PD_joint_central_regions']}/15 concordant with identically defined PD defects). Right/left eye laterality of 768-point Spectralis B-scans was verified and converted into 8 and 16 standard sectors strictly against vendor 6-sector RNFL averages (median sector disagreement 0.25 and 0.23 um for right and left eyes), completely blinded to all VF outcomes. Additional external datasets (GRAPE, UWHVF, HYGD, REFUGE, PAPILA, OCTID) failed eligibility during formal screening due to absent paired OCT, absent pointwise 24-2 TD matrices, or summary-only OCT release (Supplementary Table S1).", "plain"),
        ],
    ]

    methods_sub2 = [
        [
            ("After removing the 2 physiological blind-spot locations, the remaining 52 Humphrey 24-2 coordinates were referenced to fixation (temporal and superior positive) and divided into 8 anatomical-functional regions: 4 central zones (eccentricity <=12 deg: upper_nasal_central, upper_temporal_central, lower_nasal_central, lower_temporal_central) and 4 peripheral zones (>12 deg). Within each hemifield independently, pointwise TD <= -6 dB locations were connected via 6-degree horizontal/vertical adjacency, retaining clusters of >=3 points; a region was labeled positive when it contained at least 2 adjacent points from a qualifying cluster.", "plain"),
        ],
        [
            ("Measured VF indices (MD, TD, PD) were never provided as model inputs; all feature standardization, penalty selection, Platt scaling, and neural network early stopping were fitted strictly within the 851-eye development 5-fold splits (fixed SEED = 20261129). Five model tiers were investigated in sequence: (1) Stage 1-2 linear pointwise TD ridge regression baselines (alpha = 100) comparing 8 coarse sectors (r in [55, 85) px), 40-feature rings (8 coarse + 32 local radial-angular residuals, local_penalty = 64), population Jansonius nerve-fiber-bundle projection (anatomy), equal-capacity straight-line geometry (geometry), hemifield-mismatched controls (wrong_map), global mean RNFL (global_oct), and location priors without OCT (position_only); (2) Stage 3 direct L2 logistic regression (direct_region) and regional negative-reference percentile calibration (calibrated_direct, calibrated_td); (3) Stage 4 cross-device angular granularity expansion constructing 24-dim compatible vectors (8 coarse sectors + 16 fine 22.5-deg angular residuals, sector24) extracted identically from Harvard rings and Indiana 768-point circle scans; (4) Stage 5 wide-field 72-dim multi-ring polar representations (r in [40, 112) px) and 2D spatial-preserving CNNs (FullMapRNFLNet); and (5) Part 2A multi-seed stability and leak-free out-of-fold Platt probability scaling.", "plain"),
        ],
        [
            ("FullMapRNFLNet resampled the disc-centered [-108, +108] px field onto a dual-channel 2x32x32 tensor (z-scored valid RNFL thickness using outer-fold training statistics + binary valid-pixel mask, covering 100% of the field) without horizontal or vertical flip augmentation so quadrant orientation remained intact. Three 3x3 Conv2d-BatchNorm2d-ReLU blocks (2->16->32->32 channels) interleaved with two 2x2 MaxPool2d layers fed an AdaptiveAvgPool2d((4,4)) spatial grid, Dropout(0.35), and Linear(512, 8) predicting logits for all 8 regions jointly (PyTorch 2.4.1, BCEWithLogitsLoss, AdamW lr = 1e-3, weight_decay = 2e-2, cosine annealing T_max = 45 epochs, inner 15% stratified validation 8-zone AUC early stopping). Three independent random seeds (20261129, 20261130, 20261201) formed the 3-seed logit ensemble (cnn_ens3), alongside leak-free per-region Platt logistic scalers fitted strictly on development out-of-fold logits (cnn_seed0_platt, cnn_ens3_platt).", "plain"),
            ("20", "sup"),
            (" Four mechanistic controls probed missing-pixel geometry leakage (fullmap_cnn_mask_only), 22 non-spatial full/hemifield summary statistics (fullmap_global_stats_direct), independent within-hemifield pixel scrambling (fullmap_cnn_hemifield_scrambled), and systematic annular (r < 40, 40 <= r < 55, 55 <= r < 85, r >= 85 px), hemifield, and sliding 5x5-patch occlusion perturbations.", "plain"),
        ],
    ]

    methods_sub3 = [
        [
            ("The pre-specified locked central endpoint (Stage 3) was central regional detection rate (sensitivity) at a strict budget of 0.10 central FP regions per eye via free-response ROC (FROC) interpolation", "plain"),
            ("21", "sup"),
            (" alongside discrete threshold-enumeration verification. To demonstrate FP redistribution, whole-field budgets (0.25, 0.50, 1.00 FP/eye), fixed development-threshold migration (transferring dev 0.10/eye cutoffs without validation tuning), within-eye discordant-quadrant accuracy, within-eye central 4-quadrant ranking concordance (across eyes containing both positive and negative central regions), and MD-stratified AUC (mild MD >= -6 dB, moderate -12 <= MD < -6 dB, severe MD < -12 dB) were quantified. All 95% confidence intervals (CIs) used eye-clustered paired nonparametric bootstrap (4,000 replicates in Stage 3 sensitivity, Stage 4, Stage 5, and Part 2A/2B) to respect intra-eye correlation", "plain"),
            ("22", "sup"),
            (" in accordance with TRIPOD+AI reporting standards.", "plain"),
            ("23", "sup"),
            (f" Complete reproducible scripts, environment manifests, and verified summary JSONs are openly archived at {REPO_URL}.", "plain"),
        ],
    ]

    s4c = s4["primary_metric_contrasts_at_0.10_central_fp"]
    sel = cases["selected_cases"]
    results_text = {
        "3.1": [
            (
                f"In the Stage 1 severity-matched holdout pilot (58 pairs from 165 QC-passed Harvard-GDP eyes: "
                f"50 opposite-hemifield pairs, 8 same-hemifield pairs differing in eccentricity; Supplementary Table S2), "
                f"8-sector ridge correctly identified {s1['pairs_all']['sector']['wins']}/58 "
                f"({_pct(s1['pairs_all']['sector']['accuracy'], 1)}; 52-point MAE {s1['per_eye_holdout']['sector']['mae_dB']:.2f} dB) "
                f"compared with {s1['pairs_all']['local']['wins']}/58 ({_pct(s1['pairs_all']['local']['accuracy'], 1)}; "
                f"MAE {s1['per_eye_holdout']['local']['mae_dB']:.2f} dB) when adding 32 local ring residuals "
                f"(difference {_pp(s1['pairs_all']['local_minus_sector']['estimate'], 1)} pp, 95% CI "
                f"{_ci_pp(s1['pairs_all']['local_minus_sector']['ci95'], 1)}), matching spatial permutation controls "
                "(43/58, 74.1%). An empirical MD template achieved lower MAE (4.78 dB) yet near-chance pair localization "
                "(44.8%), confirming that coarse 8-sector thickness captures genuine spatial localization missed by pointwise MAE."
            ),
            (
                f"In Stage 2 on Harvard-GF test (n = 440 eyes, 1,626 positive regions, 522 central positives; whole-field "
                f"0.50 FP/eye), equal-capacity population Jansonius bundle mapping ({_pct(s2['models']['anatomy']['recall_at_0.50_false_areas_per_eye'])}; "
                f"central 11.11%) yielded no gain over straight-line geometry ({_pct(s2['models']['geometry']['recall_at_0.50_false_areas_per_eye'])}; "
                f"difference {_pp(s2['differences']['anatomy_minus_geometry']['delta'])} pp, 95% CI "
                f"{_ci_pp(s2['differences']['anatomy_minus_geometry']['ci95'])}), hemifield-mismatched controls "
                f"({_pct(s2['models']['wrong_map']['recall_at_0.50_false_areas_per_eye'])}), or coarse 8-sector ridge "
                f"({_pct(s2['models']['sector']['recall_at_0.50_false_areas_per_eye'])}). Across 680 discordant quadrants within 344 eyes, "
                "631 (92.8%) were peripheral-only versus 49 central-only; both models achieved 91.6% ordinary accuracy yet "
                "detected only 1/49 central-only quadrants (balanced accuracy 50.3%)."
            ),
        ],
        "3.2": [
            (
                f"Evaluating held-out Harvard-GF training (n = {s3['eyes']} eyes, {s3['central_positives']} central positives) "
                f"strictly at 0.10 central FP/eye (Table 2; Figure 2B) demonstrated that calibrated_direct "
                f"({_pct(s3['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}) and calibrated_td "
                f"({_pct(s3['models']['calibrated_td']['central_recall_at_0.10_central_false_areas_per_eye'])}) failed to outperform raw_td "
                f"pointwise ridge ({_pct(s3['models']['raw_td']['central_recall_at_0.10_central_false_areas_per_eye'])}; primary contrast "
                f"{_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_raw_td']['estimate'])} pp, 95% CI "
                f"{_ci_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_raw_td']['ci95'])}), while direct_region logistic "
                f"regression reached {_pct(s3['models']['direct_region']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                f"({_pp(s3['primary_metric_contrasts']['direct_region_minus_raw_td']['estimate'])} pp vs raw_td, 95% CI "
                f"{_ci_pp(s3['primary_metric_contrasts']['direct_region_minus_raw_td']['ci95'])}) relative to position_only "
                f"({_pct(s3['models']['position_only']['central_recall_at_0.10_central_false_areas_per_eye'])}). Applying fixed development "
                f"thresholds directly without validation refitting yielded {_pct(s3['models']['raw_td']['fixed_threshold_central_recall'])} "
                f"central recall at {s3['models']['raw_td']['fixed_threshold_central_fp_per_eye']:.3f} central FP/eye for raw_td versus "
                f"{_pct(s3['models']['calibrated_direct']['fixed_threshold_central_recall'])} at "
                f"{s3['models']['calibrated_direct']['fixed_threshold_central_fp_per_eye']:.3f} FP/eye for calibrated_direct."
            ),
            (
                f"By contrast, under a whole-field 0.50 FP/eye budget, calibrated_direct appeared to surge in central recall "
                f"({_pct(s3['models']['calibrated_direct']['central_recall_at_0.50_false_areas_per_eye'])} vs "
                f"{_pct(s3['models']['raw_td']['central_recall_at_0.50_false_areas_per_eye'])}) exclusively because central FP burden "
                f"more than tripled ({s3['models']['calibrated_direct']['central_fp_at_0.50_false_areas_per_eye']:.3f} vs "
                f"{s3['models']['raw_td']['central_fp_at_0.50_false_areas_per_eye']:.3f} FP/eye) while peripheral recall fell steeply "
                f"({_pct(s3['models']['calibrated_direct']['peripheral_recall_at_0.50_false_areas_per_eye'])} vs "
                f"{_pct(s3['models']['raw_td']['peripheral_recall_at_0.50_false_areas_per_eye'])}; overall 8-zone recall "
                f"{_pct(s3['models']['calibrated_direct']['all_recall_at_0.50_false_areas_per_eye'])} vs "
                f"{_pct(s3['models']['raw_td']['all_recall_at_0.50_false_areas_per_eye'])}). Across whole-field budgets of 0.25, 0.50, "
                "and 1.00 FP/eye (4,000 bootstraps; Figure 2A), calibrated_direct minus raw_td increased central recall by "
                "+9.69, +17.50, and +26.84 pp solely via central FP shifts of +0.122, +0.220, and +0.422/eye paired with peripheral "
                "recall losses of -18.00, -21.28, and -28.66 pp. In Indiana external Spectralis testing (n = 40, 15 central positives), "
                f"raw_td detected 7/15 ({_pct(s3_iu['models']['raw_td']['central_recall_at_0.10_central_false_areas_per_eye'])}, cAUC "
                f"{s3_iu['models']['raw_td']['mean_central_per_zone_auc']:.3f}) versus calibrated_direct 4/15 "
                f"({_pct(s3_iu['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}; -20.0 pp, 95% CI "
                f"-50.0 to +15.4); repeat VFs numerically persisted on exact same adjacent pairs in {s3_rep['7_to_90_days']['td']['central_regions_with_same_adjacent_points']}/{s3_rep['7_to_90_days']['td']['evaluable_central_low_regions']} "
                f"(7-90d, {s3_rep['7_to_90_days']['td']['index_eyes_with_central_low_region']} eyes) and {s3_rep['7_to_180_days']['td']['central_regions_with_same_adjacent_points']}/{s3_rep['7_to_180_days']['td']['evaluable_central_low_regions']} "
                f"(7-180d, {s3_rep['7_to_180_days']['td']['index_eyes_with_central_low_region']} eyes) regions (Supplementary Table S3)."
            ),
        ],
        "3.3": [
            (
                f"Quadrupling circumpapillary ring resolution on identical Harvard cohorts yielded negligible improvements at 0.10 "
                f"central FP/eye: 40-feature all_fine scored {_pct(s4['models']['all_fine']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                f"(95% CI {_ci_pct(s4['models']['all_fine']['central_recall_at_0.10_ci95'])}) versus 8-sector "
                f"{_pct(s4['models']['sector']['central_recall_at_0.10_central_false_areas_per_eye'])} (diff "
                f"{_pp(s4c['all_fine_minus_sector']['estimate'])} pp, 95% CI {_ci_pp(s4c['all_fine_minus_sector']['ci95'])}), leaving "
                "1,002/1,166 (85.9%) central positives jointly missed and alerts skewed toward upper_nasal_central (45.87%-46.48%). "
                "Constructing 24-dim cross-device 16-angular-sector features (sector24) added +0.34 pp pointwise and +0.26 pp direct on "
                "Harvard 997 eyes, and transferred to Indiana Spectralis 768-point circle scans with exact 0.00 pp change for both pointwise "
                f"(7/15 = {_pct(r2b_iu['models']['sector24_pointwise']['central_recall_at_0.10_central_false_areas_per_eye'])}, cAUC "
                f"{r2b_iu['models']['sector24_pointwise']['mean_central_per_zone_auc']:.3f} vs "
                f"{r2b_iu['models']['sector8_pointwise']['mean_central_per_zone_auc']:.3f}) and direct logistic models (4/15 = "
                f"{_pct(r2b_iu['models']['sector24_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}, cAUC "
                f"{r2b_iu['models']['sector24_direct']['mean_central_per_zone_auc']:.3f} vs "
                f"{r2b_iu['models']['sector8_direct']['mean_central_per_zone_auc']:.3f}) (Table 4; Figure 2D)."
            ),
        ],
        "3.4": [
            (
                f"Standard rings covered only {_pct(cov['eval_mean_ring_valid_share'], 1)} of valid map pixels on Harvard-GF training "
                f"(72-dim wide-field polar {_pct(cov['eval_mean_fullpolar_valid_share'], 1)}; 2x32x32 CNN grid 100%). Expanding map "
                f"coverage via FullMapRNFLNet elevated 0.10 central recall across three independent random seeds (seed0 "
                f"{_pct(r2a['models']['cnn_seed0']['central_recall_at_0.10_central_false_areas_per_eye'])}, seed1 "
                f"{_pct(r2a['models']['cnn_seed1']['central_recall_at_0.10_central_false_areas_per_eye'])}, seed2 "
                f"{_pct(r2a['models']['cnn_seed2']['central_recall_at_0.10_central_false_areas_per_eye'])}; Table 4), with the 3-seed "
                f"ensemble reaching {_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_central_false_areas_per_eye'])} (95% CI "
                f"{_ci_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_ci95'])}; "
                f"{_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_diff'])} pp vs ring8_pointwise, 95% CI "
                f"{_ci_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_ci95'])}; mean cAUC "
                f"{r2a['models']['cnn_ens3']['mean_central_per_zone_auc']:.3f} vs "
                f"{s5m['models']['ring8_pointwise']['mean_central_per_zone_auc']:.3f}; fixed dev threshold "
                f"{r2a['models']['cnn_ens3']['fixed_threshold_central_tp_regions']}/{s3['central_positives']} = "
                f"{_pct(r2a['models']['cnn_ens3']['fixed_threshold_central_recall'])} at "
                f"{r2a['models']['cnn_ens3']['fixed_threshold_central_fp_per_eye']:.3f} central FP/eye; all-8 recall at 0.50 FP/eye "
                f"{_pct(r2a['models']['cnn_ens3']['all_recall_at_0.50_false_areas_per_eye'])}). Crucially, high-threshold alert concentration "
                f"in upper_nasal_central dropped from {_pct(s5m['models']['ring8_pointwise']['quadrant_breakdown_at_emp_0.10']['upper_nasal_share_of_central_alerts'], 1)} "
                f"(ring8_pointwise) to {_pct(s5m['models']['fullmap_cnn_direct']['quadrant_breakdown_at_emp_0.10']['upper_nasal_share_of_central_alerts'], 1)} "
                f"(seed 0) and {_pct(r2a['models']['cnn_ens3']['upper_nasal_share_of_central_alerts'], 1)} (ensemble) (Figure 2C)."
            ),
            (
                f"Mechanistic controls and occlusion (Table 3; Figure 3) established three drivers of CNN performance: (1) missing-pixel "
                f"geometry carried zero meaningful discrimination (mask_only cAUC {s5m['models']['fullmap_cnn_mask_only']['mean_central_per_zone_auc']:.3f}); "
                f"(2) non-spatial summary stats ({s5m['models']['fullmap_global_stats_direct']['mean_central_per_zone_auc']:.3f}) and "
                f"within-hemifield pixel scrambling (hemifield_scrambled cAUC {s5m['models']['fullmap_cnn_hemifield_scrambled']['mean_central_per_zone_auc']:.3f}) "
                f"accounted for roughly 70% of total AUC gain via diffuse hemifield distributions; and (3) intact 2D spatial layout delivered "
                f"a statistically significant net cAUC increment of +0.023 (95% CI "
                f"{_ci_dec(s5m['ablation_contrasts']['fullmap_cnn_direct_minus_fullmap_cnn_hemifield_scrambled']['mean_central_auc_ci95'])}). "
                f"Concentric occlusion showed that an 80-pixel inner peripapillary rim (40 <= r < 55 px) caused comparable AUC drop "
                f"({-occ['r_40_55']['delta_mean_central_auc']:.3f}) to the 276-pixel standard ring (55 <= r < 85 px, "
                f"{-occ['r_55_85']['delta_mean_central_auc']:.3f}), whereas disc-margin (r < 40, {-occ['r_lt_40']['delta_mean_central_auc']:.3f}) "
                f"and far-outer (r >= 85, {-occ['r_ge_85']['delta_mean_central_auc']:.3f}) regions contributed minimally; opposing-hemifield "
                f"mapping was preserved cleanly (occluding lower-half RNFL dropped upper_nasal_central AUC by "
                f"{-occ['lower_half']['delta_per_zone_auc']['upper_nasal_central']:.3f}). Within mild glaucoma (MD >= -6 dB, 466 eyes) "
                "and moderate disease (-12 <= MD < -6 dB, 315 eyes), CNN improved cAUC over ring8_pointwise (+0.078 [0.616 vs 0.538, "
                "95% CI +0.015 to +0.143] and +0.053 [0.576 vs 0.523, +0.013 to +0.094]), and leak-free dev OOF Platt calibration improved "
                "mild-stratum 0.10/eye recall from 8.33% to 10.19% (12.04% at 3.5% FPR), though within-eye central 4-zone concordance "
                f"across 356 comparable eyes plateaued at {_pct(s5m['within_eye_central_ranking']['models']['fullmap_cnn_direct']['mean_eye_concordance'])} "
                f"vs {_pct(s5m['within_eye_central_ranking']['models']['ring8_pointwise']['mean_eye_concordance'])}. Representative cases "
                f"(Figure 4) visually illustrate mild-glaucoma and non-upper-nasal detection gains (Case A {sel[0]['case_id']}: CNN "
                f"{sel[0]['cnn_percentile']*100:.1f}% vs ring-8 {sel[0]['ring8_percentile']*100:.1f}%; Case B {sel[1]['case_id']}: CNN "
                f"{sel[1]['cnn_percentile']*100:.1f}% vs ring-8 {sel[1]['ring8_percentile']*100:.1f}%) alongside shared focal misses "
                f"without macular OCT (Case C {sel[2]['case_id']}: {sel[2]['cnn_percentile']*100:.1f}% vs {sel[2]['ring8_percentile']*100:.1f}%)."
            ),
        ],
    }

    disc_paras = [
        [
            ("By enforcing fixed central FP burden, within-eye discordant testing, and cross-release overlap exclusion across 1,888 QC-passed eyes, this investigation resolves a central paradox in glaucomatous structure-function modeling: why OCT-to-VF pipelines report persuasive cohort-wide correlations or low pointwise MAE while struggling to localize focal central 24-2 defects in individual eyes.", "plain"),
            ("10-14", "sup"),
            (" Already in our Stage 1 pilot, a non-topographic MD template achieved lower pointwise MAE (4.78 vs 5.86 dB) yet collapsed to near-chance localization accuracy on severity-matched pairs (44.8% vs 79.3% for 8-sector ridge). More subtly, evaluating models under conventional whole-field FP budgets obscures localization deficits through probability migration: at 0.50 total FP/eye, regional percentile calibration produced +17.50 pp higher apparent central recall exclusively by more than tripling central false alarms (+0.220 FP/eye) at the cost of peripheral sensitivity (-21.28 pp). Analogous to free-response localization principles in radiology", "plain"),
            ("21", "sup"),
            (" and calibration pitfalls recognized in clinical prediction modeling,", "plain"),
            ("24", "sup"),
            (" central and peripheral zone alert burdens must be stratified independently before clinical sensitivity claims are made.", "plain"),
        ],
        [
            ("Our negative locked results across both circumpapillary projection schemas and ring angular densification pinpoint where conventional peripapillary OCT pipelines hit a biophysical ceiling. Replacing straight-line angular projection with population-averaged Jansonius nerve-fiber-bundle mapping yielded identical overall localization (34.69% vs 34.50%) and missed 48 of 49 central-only discordant quadrants, while quadrupling narrow-ring predictors from 8 to 40 features left 85.9% of central positives jointly uncaptured. Crucially, cross-device transfer to Heidelberg Spectralis 768-point circle scans confirmed exact 0.00 pp change when expanding from 8 to 16 angular sectors. This convergence accords with anatomical personalization studies showing that unaligned population RNFL-to-VF maps suffer from wide inter-individual variability in fovea-to-Bruch's-membrane-opening (FoBMO) axis orientation, optic disc torsion, vessel geometry, and RGC axonal entry angles into the nerve head.", "plain"),
            ("8,9,25,26", "sup"),
            (" Without patient-specific anatomical alignment or wide-field sampling, subdividing a thin peripapillary ring merely fits correlated measurement noise along the same 1D trajectory.", "plain"),
        ],
        [
            ("Expanding receptive field coverage across the entire disc-centered RNFL map via FullMapRNFLNet broke through this narrow-ring ceiling reproducibly across three independent random seeds (17.07% ensemble recall, +3.95 pp; cAUC 0.706 vs 0.627), aligning with prior optic-nerve-head en-face and wide-field OCT deep learning studies that preserve 2D spatial context.", "plain"),
            ("11,13-15", "sup"),
            (" Unlike circumpapillary baselines -- where 97.6% of high-threshold alerts collapsed into a single zone (upper_nasal_central) -- 2D CNN models balanced detections across quadrants (44.5%-47.7% upper-nasal share) and maintained consistent cAUC advantages within mild (MD >= -6 dB: 0.616 vs 0.538) and moderate (-12 <= MD < -6 dB: 0.576 vs 0.523) glaucoma, demonstrating genuine regional topography rather than global severity grading. Rigorous mechanistic ablations excluded scanner-corner mask leakage (mask_only cAUC 0.512) and decomposed the gain into ~70% nonlinear diffuse hemifield distributions (hemifield_scrambled cAUC 0.682) plus a statistically significant +0.023 increment from intact 2D spatial structure. Concentric and hemifield occlusion further showed that the 80-pixel inner arcuate peripapillary rim (40 <= r < 55 px) carried equal predictive weight (-0.045 AUC drop) to the entire 276-pixel standard ring (-0.046), while inferior retinal occlusion selectively depressed opposing upper_nasal_central discrimination (-0.292), matching known inferotemporal macular bundle vulnerability.", "plain"),
            ("5,6", "sup"),
        ],
        [
            ("From a dataset-governance standpoint, our protocol operationalizes lessons highlighted by recent audits documenting substantial image-level duplication across public ophthalmic AI benchmarks.", "plain"),
            ("16-18", "sup"),
            (" By permanently excluding the compromised Harvard-GF validation release, screening every training and test record against the 1,000-eye Harvard-GDP reference pool for exact TD and demographic-plus-thickness collisions, transferring unrefitted development decision thresholds without validation leakage, and clustering all 4,000 bootstrap replicates strictly by eye,", "plain"),
            ("22", "sup"),
            (" the reported effect sizes avoid optimistic inflation. Publishing executable verification audits and conforming to all 27 TRIPOD+AI items further provides a reproducible benchmark for evaluating future ophthalmic spatial architectures.", "plain"),
            ("23", "sup"),
        ],
        [
            ("Clinically, however, the persistent ~62% within-eye central quadrant ranking concordance ceiling and modest absolute sensitivity (17.07% overall, ~10%-12% in mild glaucoma at 0.10 central FP/eye) carry clear translational implications. Extensive perimetric and histopathological literature establishes that central macular damage often arises as deep, localized ganglion-cell thinning within the macula that is poorly captured by peripapillary RNFL alone and undersampled by standard 24-2 grids.", "plain"),
            ("1,3,4,27,28", "sup"),
            (" Recent volumetric wide-field OCT studies combining macular ganglion cell-inner plexiform layer (GCIPL) thickness with wide-field RNFL achieve stronger prediction of central 10-degree and Pattern Deviation maps precisely because they image the soma and dendritic layers where macular vulnerability originates.", "plain"),
            ("15,29", "sup"),
            (" Accordingly, wide-field peripapillary RNFL CNNs should not be positioned to replace automated perimetry; rather, under fixed central FP control, they can serve as an upstream risk-stratified triage alert prompting targeted macular GCIPL imaging and confirmatory 10-2 visual field testing.", "plain"),
        ],
        [
            ("Four principal limitations bound interpretation and guide next steps. First, public Harvard RNFL releases omit verified OD/OS laterality, FoBMO axis tilt, and linked longitudinal participant identifiers across releases; although within-hemifield controls and Spectralis 6-sector laterality calibration mitigated asymmetry errors,", "plain"),
            ("19,26", "sup"),
            (" prospective cohorts should standardize FoBMO-aligned registration. Second, Indiana external scans are 1D Spectralis circle profiles rather than 2D wide-field thickness maps, limiting cross-device testing to 8-versus-16-sector hypotheses and leaving cross-vendor 2D CNN generalization unverified. Third, even ensemble 2D RNFL CNNs exhibit low single-test central sensitivity in early glaucoma, underscoring the ceiling of circumpapillary/peripapillary RNFL alone. Fourth, Indiana longitudinal repeat-VF confirmation involved small descriptive counts (3 to 6 central-positive eyes). Prospective multi-vendor cohorts uniting FoBMO-registered wide-field RNFL, volumetric macular GCIPL, and paired 24-2 plus 10-2 perimetry are warranted to establish whether multimodal spatial models can cross clinically actionable sensitivity thresholds.", "plain"),
            ("28,29", "sup"),
        ],
    ]

    main_body_word_count = (
        sum(_count_words("".join(t for t, _ in p)) for p in intro_paras)
        + sum(_count_words("".join(t for t, _ in p)) for p in methods_sub1 + methods_sub2 + methods_sub3)
        + sum(_count_words(t) for plist in results_text.values() for t in plist)
        + sum(_count_words("".join(t for t, _ in p)) for p in disc_paras)
    )

    body: list[str] = []
    # Title Page
    body.append(_para("ORIGINAL INVESTIGATION -- TRANSLATIONAL VISION SCIENCE & TECHNOLOGY", bold=True, align="center", font_size_half_pt=22))
    body.append(_para(MANUSCRIPT_TITLE, bold=True, align="center", space_before=120, space_after=120, font_size_half_pt=28))
    body.append(_para(f"Short Title: {RUNNING_TITLE}", align="center", space_after=180))
    body.append(_para("Authors: [First Author Full Name]1, [Co-Author Full Name]1, [Corresponding Author Full Name]1*"))
    body.append(_para("Affiliations: 1[Department of Ophthalmology, Hospital / University Name, City, Country]"))
    body.append(_para("*Corresponding Author: [Full Name, MD/PhD; Email: your_email@institution.edu; Address]"))
    body.append(_para(f"Manuscript Metrics: Abstract Word Count: {abstract_word_count} words (<250 limit); Main Text Word Count (Introduction-Discussion): {main_body_word_count} words; Title Length: {len(MANUSCRIPT_TITLE)} characters (<=150 limit); Tables: 4; Figures: 4."))
    body.append(_para("Commercial Relationships Disclosures: [Author 1 Initials], None; [Corresponding Author Initials], None (ARVO Commercial Relationships Policy compliant)."))
    body.append(_para("Funding / Grant Support: [Enter grant/institutional funding IDs here, or state: None]. Meeting Presentations: None."))
    body.append(_para(f"Data & Code Availability: All data are publicly released (Harvard-GDP, Harvard-GF, Indiana University). Analysis and audit code are archived at {REPO_URL}."))
    body.append(_para("Keywords: glaucoma; optical coherence tomography; retinal nerve fiber layer; central visual field; false-positive burden; deep learning; TRIPOD+AI."))
    body.append(_page_break())

    # Abstract
    body.append(_para("Abstract", style="Heading1"))
    for k, v in abs_parts.items():
        body.append(_rich_para([(f"{k}: ", "bold"), (v, "plain")]))
    body.append(_page_break())

    # Introduction
    body.append(_para("Introduction", style="Heading1"))
    for p in intro_paras:
        body.append(_rich_para(p))

    # Methods
    body.append(_para("Methods", style="Heading1"))
    body.append(_para("Study Cohorts, Anti-Leakage Screening, and Public Data Governance", style="Heading2"))
    for p in methods_sub1:
        body.append(_rich_para(p))
    body.append(_para("Functional Region Labeling, Model Progression, and CNN Architecture", style="Heading2"))
    for p in methods_sub2:
        body.append(_rich_para(p))
    body.append(_para("Evaluation Endpoints, Statistical Analysis, and Reproducibility", style="Heading2"))
    for p in methods_sub3:
        body.append(_rich_para(p))

    # Results
    body.append(_para("Results", style="Heading1"))
    headings_r = {
        "3.1": "Stages 1-2: Severity-Matched Pairing and Population Anatomical Bundle Limits",
        "3.2": "Stage 3: Locked Central Validation and the Whole-Field FP Redistribution Trap",
        "3.3": "Stage 4 and Cross-Device Verification: Angular Ring Granularity Is Not Limiting",
        "3.4": "Stage 5 and Part 2A: Wide-Field 2D Spatial CNN, Mechanism, and MD Reconciliation",
    }
    for sec_k in ("3.1", "3.2", "3.3", "3.4"):
        body.append(_para(headings_r[sec_k], style="Heading2"))
        for txt in results_text[sec_k]:
            body.append(_para(txt))

    # Discussion
    body.append(_para("Discussion", style="Heading1"))
    for p in disc_paras:
        body.append(_rich_para(p))

    body.append(_para("Acknowledgments and Disclosures", style="Heading2"))
    body.append(_para("The authors thank the investigators of Harvard-GDP, Harvard-GF, and the Indiana University Nerve Fiber Layer Perimetry database for making de-identified multimodal glaucoma datasets publicly available. Commercial Relationships Disclosures: [Author Initials Placeholder], None. Funding: [Grant / Institutional Support Placeholder]."))
    body.append(_page_break())

    # References (AMA)
    body.append(_para("References", style="Heading1"))
    refs = [
        "1. WuDunn D, Takusagawa HL, Rosdahl JA, et al. Central visual field testing in early glaucoma: a report by the American Academy of Ophthalmology. Ophthalmology. 2024;131(2):240-248. doi:10.1016/j.ophtha.2023.10.008",
        "2. Blumberg DM, De Moraes CG, Prager AJ, et al. Association between undetected 10-2 visual field damage and vision-related quality of life in patients with glaucoma. JAMA Ophthalmol. 2017;135(7):742-747. doi:10.1001/jamaophthalmol.2017.1396",
        "3. Traynis I, De Moraes CG, Raza AS, Liebmann JM, Ritch R, Hood DC. Prevalence and nature of early glaucomatous defects in the central 10\u00b0 of the visual field. JAMA Ophthalmol. 2014;132(3):291-297. doi:10.1001/jamaophthalmol.2013.7656",
        "4. De Moraes CG, Hood DC, Thenappan A, et al. 24-2 visual fields miss central defects shown on 10-2 tests in glaucoma suspects, ocular hypertensives, and early glaucoma. Ophthalmology. 2017;124(10):1449-1456. doi:10.1016/j.ophtha.2017.04.021",
        "5. Hood DC, Raza AS, de Moraes CG, Liebmann JM, Ritch R. Glaucomatous damage of the macula. Prog Retin Eye Res. 2013;32:1-21.",
        "6. Hood DC, Slobodnick A, Raza AS, De Moraes CG, Teng CC, Ritch R. Early glaucoma involves both deep local, and shallow widespread, retinal nerve fiber damage of the macular region. Invest Ophthalmol Vis Sci. 2014;55(2):632-649. doi:10.1167/iovs.13-13130",
        "7. Garway-Heath DF, Poinoosawmy D, Fitzke FW, Hitchings RA. Mapping the visual field to the optic disc in normal tension glaucoma eyes. Ophthalmology. 2000;107(10):1809-1815.",
        "8. Jansonius NM, Nevalainen J, Selig B, et al. A mathematical description of nerve fiber bundle trajectories and their variability in the human retina. Vision Res. 2009;49(17):2157-2163. doi:10.1016/j.visres.2009.04.029",
        "9. Turpin A, McKendrick AM. Improving personalized structure to function mapping from optic nerve head to visual field. Transl Vis Sci Technol. 2021;10(1):19. doi:10.1167/tvst.10.1.19",
        "10. Guo Z, Kwon YH, Lee K, et al. Optical coherence tomography analysis based prediction of Humphrey 24-2 visual field thresholds in patients with glaucoma. Invest Ophthalmol Vis Sci. 2017;58(10):3975-3985. doi:10.1167/iovs.17-21832",
        "11. Christopher M, Bowd C, Belghith A, et al. Deep learning approaches predict glaucomatous visual field damage from OCT optic nerve head en face images and retinal nerve fiber layer thickness maps. Ophthalmology. 2020;127(3):346-356. doi:10.1016/j.ophtha.2019.09.036",
        "12. Mariottoni EB, Datta S, Dov D, et al. Artificial intelligence mapping of structure to function in glaucoma. Transl Vis Sci Technol. 2020;9(2):19. doi:10.1167/tvst.9.2.19",
        "13. Kihara Y, Montesano G, Chen A, et al. Policy-driven, multimodal deep learning for predicting visual fields from the optic disc and OCT imaging. Ophthalmology. 2022;129(7):781-791. doi:10.1016/j.ophtha.2022.02.017",
        "14. Lazaridis G, Montesano G, Afgeh SS, et al. Predicting visual fields from optical coherence tomography via an ensemble of deep representation learners. Am J Ophthalmol. 2022;238:52-65. doi:10.1016/j.ajo.2021.12.020",
        "15. Wang D, Song D, Yang Z, et al. Pointwise prediction of pattern deviation probability maps from wide-field volumetric OCT scans. Ophthalmol Sci. 2026. doi:10.1016/j.xops.2026.101462",
        "16. Luo Y, Shi M, Tian Y, Elze T, Wang M. Harvard Glaucoma Detection and Progression: a multimodal multitask dataset and generalization-reinforced semi-supervised learning. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023:20471-20482.",
        "17. Luo Y, Tian Y, Shi M, et al. Harvard Glaucoma Fairness: a retinal nerve disease dataset for fairness learning and fair identity normalization. IEEE Trans Med Imaging. 2024;43(7):2623-2633. doi:10.1109/TMI.2024.3377552",
        "18. Endo I, Fukuhara Y, Oka S. Implications of image-level duplication in public glaucoma datasets. JAMA Ophthalmol. 2026. doi:10.1001/jamaophthalmol.2026.5155",
        "19. Indiana University School of Optometry (Swanson Lab). Retinal NFL and Perimetry Data Overview (Circumpapillary RNFL and Humphrey Visual Fields). Available at: https://nflperim.iu.edu/s/nflperimetrydata/page/dataoverview.",
        "20. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: Advances in Large Margin Classifiers. MIT Press; 1999:61-74.",
        "21. Chakraborty DP. A brief history of free-response receiver operating characteristic paradigm data analysis. Acad Radiol. 2013;20(7):915-919. doi:10.1016/j.acra.2013.03.001",
        "22. Ying GS, Maguire MG, Glynn RJ, Rosner BA. Tutorial on biostatistics: statistical analysis for correlated binary eye data. Ophthalmic Epidemiol. 2018;25(1):1-12. doi:10.1080/09286586.2017.1320413",
        "23. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.",
        "24. Van Calster B, McLernon DJ, van Smeden M, et al. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7",
        "25. Denniss J, Turpin A, McKendrick AM. Relating optical coherence tomography to visual fields in glaucoma: structure-function mapping, limitations and future applications. Clin Exp Optom. 2019;102(3):291-299. doi:10.1111/cxo.12844",
        "26. Chauhan BC, Burgoyne CF. From clinical examination of the optic disc to clinical assessment of the optic nerve head: a paradigm change. Am J Ophthalmol. 2013;156(2):218-227.e2. doi:10.1016/j.ajo.2013.04.016",
        "27. Grillo LM, Wang DL, Ramachandran R, et al. The 24-2 visual field test misses central macular damage confirmed by the 10-2 visual field test and optical coherence tomography. Transl Vis Sci Technol. 2016;5(2):15. doi:10.1167/tvst.5.2.15",
        "28. Hood DC. Improving our understanding, and detection, of glaucomatous damage: an approach based upon optical coherence tomography (OCT). Prog Retin Eye Res. 2017;57:46-75. doi:10.1016/j.preteyeres.2016.12.002",
        "29. Hashimoto Y, Asaoka R, Kiwaki T, et al. Deep learning model to predict visual field in central 10\u00b0 from optical coherence tomography measurement in glaucoma. Br J Ophthalmol. 2021;105(4):507-513. doi:10.1136/bjophthalmol-2019-315600",
    ]
    for r in refs:
        body.append(_para(r, space_after=60, font_size_half_pt=22))
    body.append(_page_break())

    # Figure Legends
    body.append(_para("Figure Legends", style="Heading1"))
    legends = [
        ("Figure 1. Multi-center public cohort selection, cross-release overlap audit, and stage allocation (N = 1,888 quality-controlled [QC] eyes). ", "Source records from Harvard-GDP, Harvard-GF test, Harvard-GF training, and Indiana University Nerve Fiber Layer Perimetry underwent overlap verification (permanently withholding Harvard-GF validation due to published cross-release duplication), standardized disc-center and ring-coverage QC, source-stratified 5-fold development (n = 851 eyes), untouched held-out validation (n = 997 eyes), and cross-device Spectralis transfer (n = 40 eyes)."),
        ("Figure 2. Evaluation traps, central localization progression, quadrant alert balance, and cross-device robustness. ", "(A) Under whole-field FP budgets (0.25, 0.50, 1.00 FP/eye), regional percentile calibration produced illusory central recall gains (+9.7, +17.5, +26.8 percentage points [pp]) solely by migrating central FP burden upward (+0.12, +0.22, +0.42 FP/eye) and reducing peripheral recall (-18.0, -21.3, -28.7 pp). (B) Matched at 0.10 central FP/eye on 997 held-out eyes, locked calibration trailed pointwise ridge (9.78% vs 13.12%), ring density expansion (40-feature ring, 13.55%) offered minimal benefit, and the 3-seed 2D CNN ensemble achieved 17.07% (+3.95 pp, 95% CI +1.31 to +7.70 pp). (C) Upper-nasal central alert concentration dropped from 97.6% (ring-8 pointwise) to 44.5% (2D CNN). (D) Consistent central recall across CNN random seeds (16.38%, 16.38%, 18.44%, ensemble 17.07%, Platt 16.12%) contrasted with identical 8- vs 16-sector transfer on Indiana Spectralis eyes (46.67% vs 46.67% pointwise; 26.67% vs 26.67% direct)."),
        ("Figure 3. Mechanistic ablations, spatial occlusion attribution, and within-severity (MD) discrimination on held-out Harvard-GF training (n = 997 eyes). ", "(A) Mean central 4-zone ROC-AUC ruled out missing-pixel mask leakage (0.512), attributed ~70% of gain to nonlinear hemifield/diffuse thickness distributions (0.682), and demonstrated a net 2D spatial increment (+0.023, 95% CI +0.003 to +0.042; intact CNN 0.705; 3-seed ensemble 0.706). (B) Occluding the inner rim (40 <= r < 55 px, 80 pixels) degraded mean central AUC (-0.045) similarly to the entire standard circumpapillary ring (55 <= r < 85 px, 276 pixels, -0.046), while inferior retinal occlusion reduced opposing upper_nasal_central AUC by -0.292. (C) FullMapRNFLNet maintained AUC gains over ring-8 pointwise ridge within mild (MD >= -6 dB, 0.616 vs 0.538, +0.078) and moderate (-12 <= MD < -6 dB, 0.576 vs 0.523, +0.053) strata."),
        ("Figure 4. Representative single-eye held-out cases showing disc-centered RNFL thickness maps (Column A), 5-fold sliding 5x5-patch CNN occlusion sensitivity (Column B, delta logit on target central zone), and measured 24-2 TD maps (Column C, dashed blue box <=12 deg, orange outline target zone). ", f"Row A ({sel[0]['case_id']}, mild MD {sel[0]['md_dB']:.2f} dB, {sel[0]['target_central_zone']}): detected by 2D CNN ({sel[0]['cnn_percentile']*100:.1f}% percentile) and missed by ring-8 ({sel[0]['ring8_percentile']*100:.1f}%). Row B ({sel[1]['case_id']}, {sel[1]['target_central_zone']}): detected by 2D CNN ({sel[1]['cnn_percentile']*100:.1f}%) versus ring-8 miss ({sel[1]['ring8_percentile']*100:.1f}%). Row C ({sel[2]['case_id']}, MD {sel[2]['md_dB']:.2f} dB, {sel[2]['target_central_zone']}): shared miss (CNN {sel[2]['cnn_percentile']*100:.1f}%, ring-8 {sel[2]['ring8_percentile']*100:.1f}%) without macular GCIPL."),
    ]
    for title_part, desc_part in legends:
        body.append(_rich_para([(title_part, "bold"), (desc_part, "plain")]))
    body.append(_page_break())

    # Editable Tables 1-4
    body.append(_para("Table 1. Multi-Center Public Cohort Eligibility, Cross-Release Anti-Leakage Screening, and Analytical Roles", style="Caption"))
    t1_h = ["Public Cohort", "Structural & VF Modalities", "Candidate", "Overlap Excl.", "QC Excl.", "Analyzed", "Analytical Role"]
    t1_r = [
        ["Harvard-GDP", "225x225 RNFL; 24-2 52-pt TD, MD", "443 (1,000 pool)", "-", "32 (14 disc+18 ring)", "411", "Stage 1 pilot; Stage 2 & 3-5 dev"],
        ["Harvard-GF (test)", "200x200 RNFL; 24-2 52-pt TD, MD", "489 glaucoma", "0 vs GDP", "49 (17 disc+32 ring)", "440", "Stage 2 eval -> Stage 3-5 dev (851)"],
        ["Harvard-GF (training)", "200x200 RNFL; 24-2 52-pt TD, MD", "1,083 glaucoma", "0 vs 1,489", "86 (23 disc+63 ring)", "997", "Held-out eval; Stages 4-5 & Part 2A"],
        ["Indiana NFL Perimetry", "Spectralis 768-pt ring; 24-2 TD/PD", "Adult PWG <=90d", "Ext. center", "Same-eye/gap QC", "40", "Cross-device (15 cTD+) & repeat VF"],
    ]
    body.append(_three_line_table(t1_h, t1_r, [1500, 2150, 1150, 820, 1480, 720, 1540]))
    body.append(_para("Abbreviations: MD, Mean Deviation; OCT, optical coherence tomography; PD, Pattern Deviation; PWG, primary glaucoma/glaucoma suspect; QC, quality control; RNFL, retinal nerve fiber layer; TD, Total Deviation; VF, visual field. Harvard-GF validation split was permanently excluded due to documented cross-release duplication with GDP.", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 2. Locked Stage 3 Central Localization and Whole-Field False-Positive Burden Redistribution (n = 997 Held-Out Eyes)", style="Caption"))
    t2_h = ["8-Sector Model (997 Eyes)", "0.10 cFP/eye Recall", "Dev Thr (Recall / FP/eye)", "0.50 Whole: Central (Recall / FP/eye)", "0.50 Whole: Periph.", "Central-Only (76) / Bal. Acc."]
    w_ord = s3["within_eye_central_vs_peripheral"]["models"]
    t2_r = []
    for k, lbl in [
        ("raw_td", "raw_td (Pointwise ridge)"),
        ("calibrated_td", "calibrated_td"),
        ("direct_region", "direct_region (Direct logit)"),
        ("calibrated_direct", "calibrated_direct (Challenger)"),
        ("position_only", "position_only (No OCT)"),
    ]:
        mm = s3["models"][k]
        wo = w_ord[k]
        t2_r.append([
            lbl,
            _pct(mm["central_recall_at_0.10_central_false_areas_per_eye"]),
            f"{_pct(mm['fixed_threshold_central_recall'])} / {mm['fixed_threshold_central_fp_per_eye']:.3f}",
            f"{_pct(mm['central_recall_at_0.50_false_areas_per_eye'])} / {mm['central_fp_at_0.50_false_areas_per_eye']:.3f}",
            _pct(mm["peripheral_recall_at_0.50_false_areas_per_eye"]),
            f"{int(wo['central_only_correct'])}/76 / {_pct(wo['balanced_accuracy'])}",
        ])
    body.append(_three_line_table(t2_h, t2_r, [2050, 1250, 1600, 1850, 1100, 1510]))
    body.append(_para("Footnotes: cFP/eye denotes central false-positive regions per eye across the 4 central <=12 deg zones (out of 1,166 central positive regions). Dev Thr applies the fixed threshold calibrated on the 851-eye development set targeting 0.10 cFP/eye.", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 3. Wide-Field 2D CNN and Mechanistic Ablations on Held-Out Harvard-GF (n = 997 Eyes)", style="Caption"))
    t3_h = ["Model Arm (Exploratory Reanalysis)", "Mean Central AUC (95% CI)", "0.10 cFP/eye Recall (95% CI)", "UN_central Share", "0.50 Whole (All / Cent. / Periph.)", "Within-Eye Rank"]
    t3_r = []
    for key, lbl in [
        ("fullmap_cnn_mask_only", "2D CNN mask-only"),
        ("ring8_pointwise", "Ring-8 pointwise TD (anchor)"),
        ("fullmap_global_stats_direct", "Global 22 non-spatial stats"),
        ("ring8_direct", "Ring-8 direct logit"),
        ("fullmap_cnn_hemifield_scrambled", "2D CNN hemifield-scrambled"),
        ("fullmap_cnn_direct", "2D CNN intact (seed 0)"),
    ]:
        mm = s5m["models"][key]
        rk = s5m["within_eye_central_ranking"]["models"][key]
        t3_r.append([
            lbl,
            f"{mm['mean_central_per_zone_auc']:.3f} ({mm['mean_central_per_zone_auc_ci95'][0]:.3f}-{mm['mean_central_per_zone_auc_ci95'][1]:.3f})",
            f"{_pct(mm['central_recall_at_0.10_central_false_areas_per_eye'])} ({_ci_pct(mm['central_recall_at_0.10_ci95'])})",
            _pct(mm["quadrant_breakdown_at_emp_0.10"]["upper_nasal_share_of_central_alerts"], 1),
            f"{_pct(mm['all_recall_at_0.50_false_areas_per_eye'])} / {_pct(mm['central_recall_at_0.50_false_areas_per_eye'])} / {_pct(mm['peripheral_recall_at_0.50_false_areas_per_eye'])}",
            _pct(rk["mean_eye_concordance"]),
        ])
    body.append(_three_line_table(t3_h, t3_r, [2000, 1600, 1850, 950, 1960, 1000]))
    body.append(_para("Footnotes: UN_central Share denotes the proportion of all central alerts at empirical 0.10 cFP/eye concentrated in upper_nasal_central. Within-Eye Rank reports concordance across 356 comparable eyes containing mixed central positive/negative zones.", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 4. Multi-Seed 2D CNN Robustness, Platt Calibration (n = 997), and Indiana 16-Sector Transfer (n = 40)", style="Caption"))
    t4_h = ["Cohort & Model Arm", "0.10 cFP/eye Recall (95% CI)", "Diff vs Baseline (95% CI)", "Mean cAUC", "UN Share", "Fixed Dev Thr (TP/FP, FP/eye)"]
    t4_r = []
    for key, lbl in [
        ("ring8_pointwise", "HV 997: ring8_pointwise"),
        ("cnn_seed0", "HV 997: cnn_seed0"),
        ("cnn_seed1", "HV 997: cnn_seed1"),
        ("cnn_seed2", "HV 997: cnn_seed2"),
        ("cnn_ens3", "HV 997: cnn_ens3 (3-seed)"),
        ("cnn_ens3_platt", "HV 997: cnn_ens3 + OOF Platt"),
    ]:
        rm = r2a["models"][key]
        diff_s = (
            "Reference"
            if key == "ring8_pointwise"
            else f"{_pp(r2a['contrasts'][f'{key}_minus_ring8_pointwise']['central_recall_0.10_diff'])} ({_ci_pp(r2a['contrasts'][f'{key}_minus_ring8_pointwise']['central_recall_0.10_ci95'])})"
        )
        t4_r.append([
            lbl,
            f"{_pct(rm['central_recall_at_0.10_central_false_areas_per_eye'])} ({_ci_pct(rm['central_recall_at_0.10_ci95'])})",
            diff_s,
            f"{rm['mean_central_per_zone_auc']:.3f}",
            _pct(rm["upper_nasal_share_of_central_alerts"], 1),
            f"{rm['fixed_threshold_central_tp_regions']}/{rm['fixed_threshold_central_fp_regions']} ({rm['fixed_threshold_central_fp_per_eye']:.3f})",
        ])
    for key, lbl, diff_s in [
        ("sector8_pointwise", "IU 40: sector8_pointwise", "Reference"),
        ("sector24_pointwise", "IU 40: sector24_pointwise (8+16)", f"{_pp(r2b_iu['contrasts']['sector24_pointwise_minus_sector8_pointwise']['central_recall_0.10_diff'])} ({_ci_pp(r2b_iu['contrasts']['sector24_pointwise_minus_sector8_pointwise']['central_recall_0.10_ci95'])})"),
        ("sector8_direct", "IU 40: sector8_direct", f"{_pp(r2b_iu['contrasts']['sector8_direct_minus_sector8_pointwise']['central_recall_0.10_diff'])}"),
        ("sector24_direct", "IU 40: sector24_direct (8+16)", f"{_pp(r2b_iu['contrasts']['sector24_direct_minus_sector8_direct']['central_recall_0.10_diff'])} vs 8-sec"),
    ]:
        im = r2b_iu["models"][key]
        t4_r.append([
            lbl,
            f"{_pct(im['central_recall_at_0.10_central_false_areas_per_eye'])} ({_ci_pct(im['central_recall_at_0.10_ci95'])})",
            diff_s,
            f"{im['mean_central_per_zone_auc']:.3f}",
            _pct(im["upper_nasal_share_of_central_alerts"], 1),
            f"{im['fixed_threshold_central_tp_regions']}/{im['fixed_threshold_central_fp_regions']} ({im['fixed_threshold_central_fp_per_eye']:.3f})",
        ])
    body.append(_three_line_table(t4_h, t4_r, [2100, 1850, 1900, 800, 950, 1760]))

    _write_docx(
        TVST_DIR / "TVST_Manuscript_Main.docx",
        "".join(body),
        _build_tvst_styles_xml(double_spaced=True),
        include_line_numbers=True,
    )
    return abstract_word_count, main_body_word_count


def _build_supplementary_material() -> None:
    body: list[str] = [
        _para("ONLINE SUPPLEMENTARY MATERIAL", bold=True, align="center", font_size_half_pt=22),
        _para(MANUSCRIPT_TITLE, bold=True, align="center", space_after=200),
        _para("Supplementary Table S1. External Public Glaucoma OCT-Visual Field Database Eligibility and Anti-Leakage Audit", style="Caption"),
    ]
    ts1_h = ["Dataset", "Released Modalities", "Coverage & Independence", "Decision"]
    ts1_r = [
        ["Harvard-GDP", "225x225 RNFL; HFA 24-2 TD/MD", "1,000 total (443 glaucoma; 411 QC)", "Included: Dev + overlap pool"],
        ["Harvard-GF (test)", "200x200 RNFL; HFA 24-2 TD/MD", "489 glaucoma; 0 dup vs GDP (440 QC)", "Included: Stage 2 & Dev"],
        ["Harvard-GF (training)", "200x200 RNFL; HFA 24-2 TD/MD", "1,083 glaucoma; 0 dup vs 1,489 (997 QC)", "Included: Held-out validation"],
        ["Harvard-GF (validation)", "200x200 RNFL; HFA 24-2 TD/MD", "22 confirmed duplicates with GDP", "Excluded permanently"],
        ["Indiana NFL Perimetry", "Spectralis 768-pt + 24-2 TD/PD", "40 eyes (<=90d, 15 cTD+, 14/15 PD)", "Included: Cross-device + repeat"],
        ["GRAPE (ZJU-2)", "Cirrus 5 global means + Octopus G1", "Lacks 8/16/2D OCT & HFA 24-2 grid", "Excluded"],
        ["UWHVF", "28,943 HFA 24-2 VFs", "No paired OCT scans", "Excluded"],
        ["HYGD / REFUGE / OCTID", "Fundus photo or categorical OCT", "No paired pointwise 24-2 TD matrices", "Excluded"],
    ]
    body.append(_three_line_table(ts1_h, ts1_r, [1900, 2600, 2700, 2160]))

    body.append(_para("Supplementary Table S2. Detailed Metrics for Stage 1 Severity-Matched Pilot (n = 58 Pairs) and Stage 2 Anatomical Bundle Contrast (n = 440 Eyes)", style="Caption", space_before=240))
    ts2_h = ["Stage / Model", "Primary Metric", "Pointwise MAE (dB) / Aux", "Contrast (95% CI)"]
    ts2_r = [
        ["Stage 1: sector (8 coarse)", "46/58 pairs (79.3%)", "MAE 5.86 dB", "Reference"],
        ["Stage 1: local (8 + 32 res)", "42/58 pairs (72.4%)", "MAE 6.10 dB", "-6.9 pp (-19.0 to +5.2)"],
        ["Stage 1: shuffled_local / MD", "74.1% / 44.8% (26/58)", "MD template MAE 4.78 dB", "Random pair order on MD"],
        ["Stage 2: Jansonius anatomy", "34.69% @ 0.50 FP/eye", "Central 11.11%; MAE 6.11 dB", "vs geometry: +0.18 pp (-1.19 to +1.48)"],
        ["Stage 2: straight geometry", "34.50% @ 0.50 FP/eye", "Central 10.92%", "49 central-only discordant: 1/49 hit"],
        ["Stage 2: wrong_map / sector / all_fine", "34.87% / 33.58% / 35.18%", "global_OCT 31.18%; pos 30.10%", "Balanced disc. acc: 50.3% vs 91.6%"],
    ]
    body.append(_three_line_table(ts2_h, ts2_r, [2600, 2100, 2300, 2360]))

    body.append(_para("Supplementary Table S3. Indiana External Repeat Visual Field Numerical Reproducibility (Descriptive)", style="Caption", space_before=240))
    ts3_h = ["Repeat Window", "Eyes Completing Repeat", "Index Central TD+ Eyes", "Central TD+ Exact Pair Repro", "Concurrent PD Agreement"]
    ts3_r = [
        ["7-90 Days", "7 eyes", "3 eyes (6 regions)", "6 / 6 (100%)", "4 / 6"],
        ["7-180 Days", "17 eyes", "6 eyes (10 regions)", "10 / 10 (100%)", "8 / 10"],
    ]
    body.append(_three_line_table(ts3_h, ts3_r, [1600, 1900, 1900, 2100, 1860]))
    body.append(_page_break())

    body.append(_para("Supplementary Table S4. Complete English 27-Item TRIPOD+AI Reporting Compliance Checklist & Reproducible Code Map", style="Caption"))
    ts4_h = ["TRIPOD+AI Item", "Topic", "Manuscript Location & Implementation Summary"]
    ts4_r = [
        ["1", "Title", "Title Page: Identifies prediction model development/validation using public OCT-VF cohorts (136 chars <= 150)."],
        ["2", "Abstract", "Page 2: 5-part structured TVST abstract (<250 words) including mandatory Translational Relevance."],
        ["3a-3b", "Background & Objectives", "Introduction: Separates locked central localization validation from exploratory ring/CNN/ablation stages."],
        ["4a-4b", "Data Sources & Timing", "Methods 2.1: Harvard-GDP, Harvard-GF test/training, Indiana Spectralis (18 same-day, median gap 5d; experiments/01_prepare_indiana.py)."],
        ["5a-5b", "Eligibility & Overlap Audit", "Table 1, Fig 1, Table S1: Standardized disc/ring QC (src/octvf/datasets.py); 0 overlap detected; GF validation permanently withheld."],
        ["6", "Treatments", "Discussion: Public cross-sectional cohorts lack IOP-lowering therapy details; predicts concurrent VF."],
        ["7", "Outcome Definition", "Methods 2.2: 8 zones (4 <=12 deg, 4 >12 deg); >=2 adj pts from >=3-pt hemifield TD <= -6 dB cluster (src/octvf/vf_geometry.py)."],
        ["8", "Predictors & Alignment", "Methods 2.1-2.2: Blind to VF; Indiana laterality verified via vendor 6-sector OCT (0.25/0.23 um error)."],
        ["9", "Missingness & Masks", "Methods 2.2: Missing pixels masked cleanly in channel 1; mask_only ablation confirmed cAUC 0.512."],
        ["10", "Sample Size / Events", "Dev 851 eyes (973 cPos); Held-out 997 eyes (1,166 cPos); Indiana 40 eyes (15 cPos, descriptive power)."],
        ["11", "Missing Data Handling", "Excluded eyes failing disc/ring QC objectively with exact counts (Table 1); no synthetic imputation."],
        ["12a", "Architecture & Training", "Methods 2.2: Ridge/logistic (alpha=100) & FullMapRNFLNet (src/octvf/models.py, SEED=20261129)."],
        ["12b", "Subgroups & Bias", "Results 3.4: MD strata, UN_central alert share (97.6%->44.5%), missing OD/OS/FoBMO limits."],
        ["12c-12d", "Calibration & CIs", "Methods 2.3: OOF Platt scaling, fixed dev threshold transfer, 4,000 eye-clustered bootstrap 95% CIs (src/octvf/evaluation.py)."],
        ["13-15", "Governance & Sharing", f"Public de-identified secondary data; MIT code & audit (experiments/09_audit_all_stages.py) at {REPO_URL}."],
        ["16-24", "Flow & Performance", "Results 3.1-3.5, Tables 1-4, Tables S2-S3: Full flow, Stage 1-6 estimates with CIs (experiments/02..08)."],
        ["25", "Model Interpretability", "Fig 3B & Fig 4: Concentric/hemifield occlusion (-0.292 opposing UN drop) & 5x5 sliding heatmaps (experiments/07_stage5_mechanistic_ablations.py)."],
        ["26-27", "Limitations & Implications", "Discussion: Missing GCIPL/10-2/FoBMO angle, ~62% ceiling; establishes FP-controlled benchmark."],
    ]
    body.append(_three_line_table(ts4_h, ts4_r, [1200, 1900, 6260]))

    _write_docx(
        TVST_DIR / "TVST_Supplementary_Material.docx",
        "".join(body),
        _build_tvst_styles_xml(double_spaced=False),
        include_line_numbers=False,
    )


def _build_cover_letter() -> None:
    paragraphs = [
        "# Cover Letter -- Translational Vision Science & Technology (TVST)",
        "",
        "**Date**: November 29, 2026  ",
        "",
        "**To**: Editor-in-Chief and Editorial Board, *Translational Vision Science & Technology (TVST)*  ",
        "",
        f"**Manuscript Title**: *{MANUSCRIPT_TITLE}*  ",
        "",
        "Dear Editors,",
        "",
        "We are pleased to submit our original investigation for publication in *Translational Vision Science & Technology (TVST)*. Our manuscript aligns directly with *TVST*'s translational mission at the interface of quantitative ocular imaging, artificial intelligence, and glaucoma clinical testing.",
        "",
        "Deep learning and regression models predicting visual fields from circumpapillary optical coherence tomography (OCT) retinal nerve fiber layer (RNFL) thickness frequently report encouraging whole-field metrics, leading clinicians to ask whether routine peripapillary OCT can detect focal central macular damage without dense 10-2 perimetry. Across **1,888 quality-controlled eyes** from three public multi-center cohorts (Harvard-GDP, Harvard-GF, and Indiana University Nerve Fiber Layer Perimetry), audited for cross-release duplication (permanently excluding the duplicated Harvard-GF validation split), our study provides three concrete translational advances:",
        "",
        "1. **Exposing the Whole-Field False-Positive Redistribution Trap**: In our locked held-out validation cohort (`n = 997` eyes, `1,166` central positives), regional percentile calibration appeared to boost central detection (`29.16%` vs `11.66%`) under a `0.50` whole-field false-positive (FP)/eye budget strictly by shifting central FP burden upward (`0.303` vs `0.083`/eye) and eroding peripheral recall (`27.54%` vs `48.82%`). When central FP burden was locked at `0.10` central FP regions/eye, calibration trailed pointwise ridge (`9.78%` vs `13.12%`).",
        "2. **Disproving Circumpapillary Angular Resolution Limits Across Devices**: Neither Jansonius population fiber-bundle mapping (`34.69%` vs `34.50%` on `n = 440` eyes) nor increasing narrow-ring angular sectors (`8` to `40` on Harvard; `8` to `16` extracted blinded to VF outcomes from 768-point Spectralis circle scans in `n = 40` Indiana eyes, `0.00 pp` transfer difference) resolved central localization failure.",
        "3. **Mechanistic Validation and Honest Ceiling of Wide-Field 2D CNNs**: Expanding spatial coverage to full `2x32x32` RNFL maps (`FullMapRNFLNet`, 3 random seeds) increased `0.10` central detection to **`17.07%`** (`+3.95 pp`, 95% CI `+1.31` to `+7.70`; central AUC `0.706` vs `0.627`), eliminated single-quadrant alert monopoly (`97.6%` -> `44.5%`-`47.7%`), and preserved within-mild-glaucoma AUC gains (`0.616` vs `0.538`). Mechanistic controls ruled out mask leakage (`cAUC 0.512`) and demonstrated inner arcuate rim (`40 <= r < 55` px) and opposing-hemifield sensitivity (`-0.292`), while transparently reporting a ~`62%` within-eye ranking ceiling without macular GCIPL.",
        "",
        f"This submission adheres strictly to *TVST* formatting requirements (136-character title, <250-word structured abstract with Translational Relevance, double-spaced continuously line-numbered manuscript, RGB 300-DPI TIFF figures, AMA references, and **27/27 TRIPOD+AI** compliance). Complete open-source analysis code and audit manifests are publicly available at {REPO_URL}. All authors have approved this submission, report no competing commercial relationships under ARVO policy, and confirm this work is not under consideration elsewhere.",
        "",
        "Sincerely,  ",
        "**[Corresponding Author Full Name, MD/PhD]**  ",
        "[Department of Ophthalmology, Institution Placeholder]  ",
        "[Email: your_email@institution.edu]",
    ]
    md_path = TVST_DIR / "TVST_Cover_Letter.md"
    md_path.write_text("\n".join(paragraphs) + "\n", encoding="utf-8")

    docx_body = []
    for line in paragraphs:
        if not line:
            continue
        clean = line.replace("**", "").replace("*", "")
        is_heading = line.startswith("# ")
        docx_body.append(_para(clean.lstrip("# "), bold=is_heading, font_size_half_pt=24 if is_heading else 22, space_after=120))
    _write_docx(
        TVST_DIR / "TVST_Cover_Letter.docx",
        "".join(docx_body),
        _build_tvst_styles_xml(double_spaced=False),
        include_line_numbers=False,
    )


def _build_checklist(fig_stats: list[tuple[str, int, int, int]], abs_wc: int, body_wc: int) -> None:
    lines = [
        "# TVST Editorial Manager Submission Checklist",
        "",
        f"All submission files strictly follow *Translational Vision Science & Technology (TVST)* author instructions and reference {REPO_URL}.",
        "",
        "## 1. Upload Package Contents (7 Files)",
        "",
        "1. `TVST_Manuscript_Main.docx` (Title Page, Abstract, Introduction-Discussion, References, Figure Legends, Editable Tables 1-4; zero embedded images)",
        f"   - Title length: `{len(MANUSCRIPT_TITLE)}` chars (<=150 limit)",
        f"   - 5-part Structured Abstract (incl. Translational Relevance): `{abs_wc}` words (<250 limit)",
        f"   - Main Text Word Count (Introduction-Discussion): `{body_wc}` words",
        "   - Styling: 12 pt Times New Roman, double-spaced, continuous line numbers, footer page numbers, AMA superscript citations",
        "2. `Figures_TIFF_300DPI/` (Standalone RGB LZW-compressed 300x300 DPI TIFF files):",
    ]
    for name, w, h, sz in fig_stats:
        lines.append(f"   - `{name}`: `{w}x{h}` px | `RGB` | `300x300 DPI` | `{sz // 1024} KB`")
    lines.extend([
        "3. `TVST_Supplementary_Material.docx` (Supplementary Tables S1-S3 + English 27-item TRIPOD+AI Table S4)",
        "4. `TVST_Cover_Letter.docx` (or plain-text `TVST_Cover_Letter.md`)",
        "",
        "## 2. Three Placeholders to Complete Before Final Upload",
        "",
        "Open `TVST_Manuscript_Main.docx` and `TVST_Cover_Letter.docx` and replace:",
        "1. `[First Author Full Name]`, `[Co-Author Full Name]`, `[Corresponding Author Full Name]`, affiliation, and corresponding email/address.",
        "2. `Commercial Relationships Disclosures` author initials (e.g., `E.W., None`).",
        "3. `Funding / Grant Support` grant numbers (or `None`).",
    ])
    (TVST_DIR / "TVST_Submission_Checklist.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    m = json.loads(MASTER_AUDIT_JSON.read_text(encoding="utf-8"))
    cases = json.loads(REPRESENTATIVE_CASES_JSON.read_text(encoding="utf-8"))
    fig_stats = _export_production_figures()
    abs_wc, body_wc = _build_main_manuscript(m, cases)
    _build_supplementary_material()
    _build_cover_letter()
    _build_checklist(fig_stats, abs_wc, body_wc)
    print(f"TVST submission package built under {TVST_DIR}")
    print(f"Title chars: {len(MANUSCRIPT_TITLE)} | Abstract words: {abs_wc} | Main body words: {body_wc}")
    for name, w, h, sz in fig_stats:
        print(f"  {name}: {w}x{h} px, {sz // 1024} KB")


if __name__ == "__main__":
    main()
