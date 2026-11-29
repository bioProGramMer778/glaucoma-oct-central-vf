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
            f"Match-screened Harvard cohorts included 851 development (973 central positives, "
            f"420 eyes) and {s3['eyes']} held-out Harvard-GF eyes ({s3['central_positives']:,} "
            f"central positives, {s3['central_positive_eyes']} eyes <=12 deg; {s3['peripheral_positives']:,} "
            f"peripheral), plus {s3_iu['eyes']} Indiana Spectralis eyes ({s3_iu['central_positives']} "
            f"central positives, {s3_iu['central_positive_eyes']} eyes). Primary endpoint was central "
            "recall at 0.10 central FP/eye; exploratory models tested 16-sector and 40-feature "
            "rings, two-dimensional (2D) convolutional neural networks (CNNs; 3 seeds), within-eye "
            "concordance, and area under the receiver operating characteristic curve (AUC)."
        ),
        "Results": (
            "On direct logistic, calibration raised central recall from 0.60% to 29.16% "
            "(+28.56 percentage points [pp]; central FP +0.296/eye; peripheral -28.23 pp) at "
            "whole-field 0.50 FP/eye, yet lowered it from 14.41% to 9.78% (-4.63 pp) at 0.10 "
            "central FP/eye (ridge 13.12%). Denser rings shifted recall +0.43 pp (Harvard) and "
            "0.00 pp (Indiana, 95% confidence interval [CI] -7.14 to +29.41). Three-seed CNN reached "
            f"{_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_central_false_areas_per_eye'])} "
            f"({_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_diff'])} pp vs ridge; "
            f"AUC {r2a['models']['cnn_ens3']['mean_central_per_zone_auc']:.3f} vs "
            f"{s5m['models']['ring8_pointwise']['mean_central_per_zone_auc']:.3f}; cutoff 15.44% at 0.080 central FP/eye), "
            "with uncertain seed-0 concordance differences (62.17% vs 61.05% ridge, 62.64% direct)."
        ),
        "Conclusions": (
            "Whole-field FP budgets invert perceived calibration effects on central localization "
            "(0.60% to 29.16% vs 14.41% to 9.78% at matched central FP), whereas wide-field RNFL "
            "CNNs yield modest sensitivity without clear within-eye ranking gains."
        ),
        "Translational Relevance": (
            "Separate central FP budgets and transferred cutoffs prevent whole-field "
            "redistribution artifacts in central glaucoma OCT evaluation."
        ),
    }
    abstract_word_count = sum(_count_words(f"{k}: {v}") for k, v in abs_parts.items())
    if abstract_word_count >= 250:
        raise ValueError(f"TVST abstract limit violated: {abstract_word_count} >= 250 words")

    intro_paras = [
        [
            ("Glaucomatous neurodegeneration involving the central 10 to 12 degrees of visual fixation disproportionately impairs reading fluency, facial recognition, mobility, and vision-related quality of life even during nominally early disease.", "plain"),
            ("1,2", "sup"),
            (" Clinical structure-function studies demonstrate that standard 6-degree-spaced 24-2 perimetry contains only four paracentral locations inside the central 8 degrees ((+-3, +-3) deg; radial eccentricity r = 4.24 deg) and 12 locations total within r <= 12 deg (three per quadrant), frequently missing early macular defects confirmed on denser 10-2 visual field (VF) testing.", "plain"),
            ("3,4", "sup"),
        ],
        [
            ("Neuro-anatomically, retinal ganglion cell (RGC) axons originating in the inferior macular vulnerability zone course arcuately toward the inferotemporal sector of the optic nerve head, whereas papillomacular fibers serving the nasal central region enter more temporally.", "plain"),
            ("5-9", "sup"),
            (" Encouraged by strong cohort-wide global correlations, numerous statistical regression and deep learning pipelines have been proposed to infer pointwise 24-2 sensitivities, Total Deviation (TD), or Pattern Deviation (PD) maps directly from optical coherence tomography (OCT) retinal nerve fiber layer (RNFL) thickness.", "plain"),
            ("10-15", "sup"),
        ],
        [
            ("Translating cohort-level summary accuracy (such as pointwise mean absolute error [MAE] or correlation) into trustworthy single-eye localization of focal central VF defects, however, remains vulnerable to three underappreciated methodological pitfalls. First, global disease severity confounding rewards models that rank overall glaucomatous stage rather than intra-eye spatial topography. Second, under conventional whole-field false-positive (FP) budgets, regional percentile calibration or location priors can shift central score distributions upward -- inflating apparent central sensitivity strictly by migrating false alarms from peripheral quadrants into central quadrants. Third, routine clinical and AI summaries collapse two-dimensional (2D) wide-field RNFL maps onto thin circumpapillary circle scans or 8 to 12 coarse sectors that omit over 70% of mapped pixels, potentially losing pre-peripapillary arcuate geometry.", "plain"),
        ],
        [
            ("To disentangle genuine localized structural signal from evaluation artifacts across multiple centers and OCT devices, we assembled 1,888 quality-controlled (QC) glaucoma eyes from three public cohorts under automated cross-release match screening. We first conducted retrospective held-out analyses assessing severity-matched pair discrimination (n = 410 eyes), equal-capacity Jansonius fiber-bundle projection (n = 440 eyes), and Stage 3 central regional detection at a 0.10 central FP/eye budget on 997 reserved Harvard-GF eyes, alongside external Spectralis circle-scan transfer (n = 40 eyes) and descriptive whole-field FP redistribution. We then performed exploratory mechanistic reanalyses reusing the same 997 held-out eyes to test circumpapillary angular ring expansion against a wide-field 2D spatial-preserving convolutional neural network (CNN) across random seeds, out-of-fold (OOF) Platt scaling, spatial occlusion perturbations, within-eye quadrant ranking, and Mean Deviation (MD) severity strata.", "plain"),
        ],
    ]

    methods_sub1 = [
        [
            ("This investigation performed secondary analysis of three public, de-identified multimodal datasets whose original institutional ethics and consent terms differed by source. The Harvard-GDP and Harvard-GF retrospective cohorts (patients tested at Massachusetts Eye and Ear between 2010 and 2021) were approved by the Massachusetts Eye and Ear Institutional Review Board (IRB) in accordance with the Declaration of Helsinki with an IRB waiver of informed consent.", "plain"),
            ("16,17", "sup"),
            (" The Indiana University Nerve Fiber Layer (NFL) Perimetry repository was collected under Indiana University IRB approval with written participant informed consent, as documented in the source cohort publication and data portal.", "plain"),
            ("18,19", "sup"),
            (" Because our secondary analyses used exclusively publicly released de-identified files without participant contact or cross-dataset re-identification, separate IRB approval and additional informed consent were not required. This retrospective secondary-data study was not publicly registered, and no patients or members of the public participated in design, conduct, or reporting. Although Harvard source articles report 2010-2021 testing windows, individual examination calendar dates and intraocular pressure-lowering treatment histories are absent from the Harvard release files, and Indiana releases visit timing only as days elapsed since an anonymized reference date. Standard 2D Harvard RNFL maps underwent automated match screening and objective optic-disc center (<=36 px from center) and >=50% 32-subsector ring QC, whereas Indiana 768-point circle scans underwent separate circle-scan QC (Table 1; Figure 1).", "plain"),
        ],
        [
            ("From Harvard-GDP (1,000 public records; 443 glaucoma-positive; 225x225 RNFL thickness maps paired with 52-point Humphrey 24-2 TD and MD), 411 glaucoma eyes passed 2D QC (excluding 18 for insufficient ring coverage and 14 for unresolved disc center); all 1,000 source records were retained as the reference match-screening pool.", "plain"),
            ("16", "sup"),
            (" For Stage 1 pilot development (245 eyes) and holdout evaluation (165 eyes), 1 QC-passed glaucoma eye (data_0762, alongside 2 non-glaucoma checks) had already been excluded during initial technical prototyping, leaving 410 GDP eyes in Stage 1 while all 411 QC-passed GDP eyes entered Stages 2 to 6. Within Harvard-GF (200x200 RNFL maps verified by cyclic redundancy check [CRC] ZIP extraction), source documentation specifies one-eye-per-subject sampling across 3,300 subjects (2,100 training, 300 validation, 900 test),", "plain"),
            ("17", "sup"),
            (" whereas published audits discovered 22 exact 52-point TD and MD matches between Harvard-GDP and Harvard-GF validation (without verifying voxel-level OCT identity).", "plain"),
            ("20", "sup"),
            (f" Accordingly, the 300-subject Harvard-GF validation split (176 glaucoma) was permanently withheld. Before modeling, our automated screen (audit_overlap in src/octvf/datasets.py) checked Harvard-GF test (489 glaucoma records against 1,000 GDP reference records) and Harvard-GF training (1,083 glaucoma records against 1,489 GDP + GF test reference records) using: (1) exact serialized 52-point TD vector equality against both the Harvard reference pool and already-screened records within the same GF split; and (2) demographic-gated screening against the reference pool within candidates sharing sex and race within <=1 year of age for either near-matching VF (|MD diff| <= 0.5 dB, mean |TD diff| <= 1.0 dB, and Pearson r >= 0.97) or a 24x24 normalized RNFL thickness fingerprint match up to horizontal reflection (>=320 jointly finite cells, mean absolute difference <= 6 um, and Pearson r >= 0.985). Zero records were flagged under these rules (0/489 GF test; 0/1,083 GF training). Because cross-release participant identifiers are absent across public releases, however, same-patient or same-eye overlap at another visit with larger longitudinal change cannot be definitively excluded. QC retained 440 GF test eyes (excluding 32 ring, 17 disc; 1,626 positive regions, 522 positive central regions) and {s3['eyes']} GF training eyes (excluding 63 ring, 23 disc; {s3['central_positives']} positive central regions across {s3['central_positive_eyes']} eyes [29.2% of 3,988 central regions] and {s3['peripheral_positives']} positive peripheral regions). Following Stage 2, GDP and GF test were merged into a release-stratified 5-fold cross-validation (CV) development cohort (851 eyes; 973 positive central regions across 420 eyes), reserving GF training as the held-out Stage 3 evaluation set.", "plain"),
        ],
        [
            (f"External cross-device 1D transfer was evaluated in the Indiana University NFL Perimetry cohort (Heidelberg Spectralis 768-point circumpapillary circle scans paired with 24-2 pointwise TD, PD, and longitudinal repeat VFs).", "plain"),
            ("18,19", "sup"),
            (f" From 77 adult primary glaucoma or glaucoma suspect (PWG) subjects (57 with eligible OCT circle scans, quality >=20, diameter 3.3-3.7 mm; 77 with reliable SITA-Standard 24-2 VFs), selecting one eye per subject within OCT-VF interval <=90 days yielded {s3_iu['eyes']} paired eyes (18 same-day; median interval 5 days). All 40/40 analyzed Indiana eyes had complete pointwise index PD, exhibiting {s3_iu['central_positives']} positive central TD regions across {s3_iu['central_positive_eyes']} eyes (9.4% of 160 central regions vs 29.2% in Harvard GF training; {s3_iu['TD_PD_regional_agreement']['TD_PD_joint_central_regions']}/15 concordant with identically defined PD defects). Right/left eye (OD/OS) laterality of 768-point Spectralis B-scans was verified and converted into 8 and 16 standard sectors strictly against vendor 6-sector RNFL averages (median sector disagreement 0.25 and 0.23 um for OD and OS), blinded to all VF outcomes. Other public datasets (GRAPE, UWHVF, HYGD, REFUGE, PAPILA, OCTID) failed eligibility due to absent paired OCT, absent pointwise 24-2 TD matrices, or summary-only OCT release (Supplementary Table S1).", "plain"),
        ],
    ]

    methods_sub2 = [
        [
            ("After removing the 2 physiological blind-spot locations, the remaining 52 Humphrey 24-2 coordinates were referenced to fixation (temporal and superior positive) and partitioned radially into 8 anatomical-functional regions: 4 central zones (eccentricity r <= 12 deg; 3 test points per quadrant = 12 central locations total: (+-3, +-3), (+-3, +-9), and (+-9, +-3) deg, excluding (+-9, +-9) deg at 12.73 deg: upper_nasal_central, upper_temporal_central, lower_nasal_central, lower_temporal_central) and 4 peripheral zones (r > 12 deg; 40 peripheral locations total, comprising 11 nasal peripheral and 9 temporal peripheral locations per hemifield after removing the 2 temporal blind spots). Within each hemifield independently, pointwise TD <= -6 dB locations were connected via 6-degree horizontal/vertical adjacency, retaining clusters of >=3 points; a region was labeled positive when it contained at least 2 adjacent points from a qualifying cluster.", "plain"),
        ],
        [
            ("Measured VF indices (MD, TD, PD) were excluded from all OCT model inputs; only the non-spatial Stage 1 empirical MD template (md_reference) explicitly used measured MD as a severity-only reference comparator. No synthetic oversampling, undersampling, or class-reweighting methods were applied during model training, and no demographic fairness constraints or subgroup fairness recalibrations were applied; zone imbalance and alert skew were examined at evaluation via fixed central FP/eye operating points, within-eye balanced accuracy, quadrant alert shares, and MD severity strata. Training cohorts strictly followed the sequential study stages: in Stage 1, ridge hyperparameters were tuned via 5-fold CV and refitted exclusively on the 245-eye Harvard-GDP pilot development subset prior to evaluating the 165-eye GDP holdout subset (58 pairs); in Stage 2, mapped ridge baselines (anatomy, geometry, wrong_map, 8-sector, 40-feature all_fine), global mean RNFL (global_oct), and location priors (position_only) were tuned via 5-fold CV (SEED = 20261128) and refitted exclusively on the 411 QC-passed Harvard-GDP eyes prior to evaluating the 440 QC-passed Harvard-GF test eyes. Only after Stage 2 was completed were those 411 GDP and 440 GF test eyes merged into the 851-eye release-stratified 5-fold CV development cohort (SEED = 20261129, stratified by Harvard-GDP vs Harvard-GF test only) for Stages 3 to 6. Within Stages 3 to 6, multi-output ridge regression (scipy.linalg.solve; alpha = 100 in Stage 3; alpha = 100 and local_penalty = 64 selected by 5-fold OOF Spearman rank correlation in Stage 4) and Stage 3 SciPy L-BFGS-B L2-penalized per-zone logistic regression (direct_region; tuning alpha in {0.1, 1, 10, 100} by 5-fold OOF mean 8-zone AUC selected alpha = 0.1) standardized predictors inside each training fold during CV and refitted on all 851 development eyes for held-out (n = 997) and external Indiana (n = 40) evaluation. NegativeReference regional percentile calibrations (calibrated_direct, calibrated_td) and per-zone Platt scalers (cnn_seed0_platt, cnn_ens3_platt) were fitted strictly on pooled 851-eye development OOF scores/logits, with no post-evaluation model updating. Stage 4 constructed 24-dim compatible vectors (8 coarse sectors + 16 fine 22.5-deg angular residuals, sector24) extracted identically from Harvard rings and Indiana 768-point scans.", "plain"),
        ],
        [
            ("FullMapRNFLNet resampled the disc-centered [-108, +108] px field onto a dual-channel 2x32x32 tensor (channel-0 valid RNFL thickness z-scored using outer-fold inner-training statistics + channel-1 binary valid-pixel mask, covering 100% of the field) without horizontal or vertical flip augmentation so quadrant orientation remained intact. Inside each outer development fold, 85%/15% release-stratified inner splits used the inner training subset for normalization and weight updates and the inner validation subset for early stopping by mean 8-zone AUC (patience = 10, max 45 epochs; PyTorch 2.4.1, BCEWithLogitsLoss, AdamW lr = 1e-3, weight_decay = 2e-2, cosine annealing T_max = 45), averaging all 5 outer-fold models for held-out prediction. Three Conv2d-BatchNorm2d-ReLU blocks (2->16->32->32) interleaved with two 2x2 MaxPool2d layers fed AdaptiveAvgPool2d((4,4)), Dropout(0.35), and Linear(512, 8). Three independent random seeds (20261129, 20261130, 20261201) formed the 3-seed logit ensemble (cnn_ens3), quantifying training-run variability rather than external validation, alongside development OOF Platt calibration.", "plain"),
            ("21", "sup"),
            (" Four exploratory perturbation arms probed mask geometry alone (fullmap_cnn_mask_only), 22 non-spatial summary statistics (fullmap_global_stats_direct), within-hemifield pixel scrambling (fullmap_cnn_hemifield_scrambled), and annular (r < 40, 40 <= r < 55, 55 <= r < 85, r >= 85 px), hemifield, and sliding 5x5-patch occlusion sensitivity.", "plain"),
        ],
    ]

    methods_sub3 = [
        [
            ("Stage 3 was conducted as a retrospective held-out evaluation on the reserved 997 Harvard-GF training eyes (no external prospective registration or independent pre-evaluation freeze timestamp exists). The primary Stage 3 endpoint was central regional detection rate (sensitivity) at 0.10 central FP regions per eye via free-response ROC (FROC) interpolation,", "plain"),
            ("22", "sup"),
            (" with calibrated_direct minus pointwise ridge (raw_td) designated as the primary contrast and compared alongside uncalibrated direct_region. Because interpolated FROC operating points derive thresholds from evaluation-set negative scores, we explicitly separated them from unrefitted fixed development-threshold transfer (applying fixed 851-eye dev 0.10/eye cutoffs without test-label tuning). Whole-field FP burden sweeps (0.25, 0.50, 1.00 FP/eye) were conducted as descriptive follow-up analyses after initial Stage 3 evaluation. Stages 4 to 6 (including all_fine 40-feature rings, Part 2A 3-seed CNNs, MD strata [mild MD >= -6 dB, moderate -12 <= MD < -6 dB, severe MD < -12 dB], and within-eye central 4-quadrant ranking concordance across mixed eyes) represent exploratory reanalyses reusing the same 997 held-out eyes without formal multiplicity adjustment. All 95% confidence intervals (CIs) used paired nonparametric bootstrap resampling to respect pairing or intra-eye correlation", "plain"),
            ("23", "sup"),
            (" -- specifically 20,000 pair resamples in Stage 1, 2,000 eye-clustered resamples in Stage 2 and the primary Stage 3 evaluation, and 4,000 eye-clustered resamples in the descriptive Stage 3 redistribution follow-up and exploratory Stages 4 to 6 -- aligned with TRIPOD+AI reporting standards.", "plain"),
            ("24", "sup"),
            (f" Complete executable code and verified audit outputs are archived at {REPO_URL}.", "plain"),
        ],
    ]

    s4c = s4["primary_metric_contrasts_at_0.10_central_fp"]
    s5_c_dir = s5m["ablation_contrasts"]["fullmap_cnn_direct_minus_ring8_direct"]
    s5_rk = s5m["within_eye_central_ranking"]["models"]
    s5_rk_c = s5m["within_eye_central_ranking"]["contrasts"]
    iu8_pct = _pct(r2b_iu["models"]["sector8_pointwise"]["central_recall_at_0.10_central_false_areas_per_eye"])
    sel = cases["selected_cases"]
    results_text = {
        "3.1": [
            (
                f"In the Stage 1 severity-matched holdout pilot (58 pairs from 165 QC-passed Harvard-GDP eyes: "
                f"50 opposite-hemifield pairs, 8 same-hemifield pairs differing in eccentricity; 20,000 pair bootstraps; Supplementary Table S2), "
                f"8-sector ridge correctly identified {s1['pairs_all']['sector']['wins']}/58 "
                f"({_pct(s1['pairs_all']['sector']['accuracy'], 1)}; 52-point MAE {s1['per_eye_holdout']['sector']['mae_dB']:.2f} dB) "
                f"compared with {s1['pairs_all']['local']['wins']}/58 ({_pct(s1['pairs_all']['local']['accuracy'], 1)}; "
                f"MAE {s1['per_eye_holdout']['local']['mae_dB']:.2f} dB) when adding 32 local ring residuals "
                f"(difference {_pp(s1['pairs_all']['local_minus_sector']['estimate'], 1)} pp, 95% CI "
                f"{_ci_pp(s1['pairs_all']['local_minus_sector']['ci95'], 1)}), matching spatial permutation controls "
                "(43/58, 74.1%). The measured-MD comparator (md_reference) achieved lower pointwise MAE (4.78 dB) yet scored "
                "26.0/58 (44.8% using half-credit scoring from 24 wins and 4 ties), confirming that 8-sector RNFL captures "
                "within-cohort spatial asymmetry missed by pointwise MAE."
            ),
            (
                f"In Stage 2 on Harvard-GF test (n = 440 eyes, 1,626 positive regions, 522 positive central regions; whole-field "
                f"0.50 FP/eye; 2,000 eye bootstraps), equal-capacity population Jansonius bundle mapping ({_pct(s2['models']['anatomy']['recall_at_0.50_false_areas_per_eye'])}; "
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
                f"Evaluating the held-out Harvard-GF training set (n = {s3['eyes']} eyes, {s3['central_positives']} positive central regions across {s3['central_positive_eyes']} eyes) "
                f"at the empirical 0.10 central FP/eye operating point (Table 2; Figure 2B; 2,000 eye bootstraps) showed that "
                f"calibrated_direct ({_pct(s3['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}) and calibrated_td "
                f"({_pct(s3['models']['calibrated_td']['central_recall_at_0.10_central_false_areas_per_eye'])}) failed to outperform raw_td "
                f"pointwise ridge ({_pct(s3['models']['raw_td']['central_recall_at_0.10_central_false_areas_per_eye'])}; primary Stage 3 contrast "
                f"{_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_raw_td']['estimate'])} pp, 95% CI "
                f"{_ci_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_raw_td']['ci95'])}). Crucially, on the direct same-model comparison, "
                f"regional calibration reduced direct_region recall from {_pct(s3['models']['direct_region']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                f"to {_pct(s3['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                f"({_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_direct_region']['estimate'])} pp, 95% CI "
                f"{_ci_pp(s3['primary_metric_contrasts']['calibrated_direct_minus_direct_region']['ci95'])}), while direct_region differed from raw_td "
                f"by {_pp(s3['primary_metric_contrasts']['direct_region_minus_raw_td']['estimate'])} pp (95% CI "
                f"{_ci_pp(s3['primary_metric_contrasts']['direct_region_minus_raw_td']['ci95'])}) versus position_only "
                f"({_pct(s3['models']['position_only']['central_recall_at_0.10_central_false_areas_per_eye'])}). Transferring fixed 851-eye development "
                f"thresholds without validation refitting yielded {_pct(s3['models']['raw_td']['fixed_threshold_central_recall'])} "
                f"central recall at {s3['models']['raw_td']['fixed_threshold_central_fp_per_eye']:.3f} central FP/eye for raw_td, "
                f"{_pct(s3['models']['direct_region']['fixed_threshold_central_recall'])} at {s3['models']['direct_region']['fixed_threshold_central_fp_per_eye']:.3f} for direct_region, and "
                f"{_pct(s3['models']['calibrated_direct']['fixed_threshold_central_recall'])} at "
                f"{s3['models']['calibrated_direct']['fixed_threshold_central_fp_per_eye']:.3f} FP/eye for calibrated_direct."
            ),
            (
                f"Conversely, in descriptive follow-up sweeps under a whole-field 0.50 FP/eye budget (4,000 eye bootstraps; Figure 2A), "
                f"calibrated_direct inflated apparent central recall both on the same-model transition (direct_region 0.60% -> calibrated_direct 29.16%, "
                "+28.56 pp, 95% CI +24.38 to +32.84; central FP 0.007 -> 0.303/eye [+0.296/eye]; peripheral recall 55.77% -> 27.54% "
                "[-28.23 pp, 95% CI -31.55 to -23.53]) and relative to raw_td (29.16% vs 11.66%, +17.50 pp; central FP 0.303 vs 0.083/eye "
                "[+0.220/eye]; peripheral recall 27.54% vs 48.82% [-21.28 pp]; all-8 recall 28.04% vs 37.28%). Across whole-field budgets "
                "of 0.25, 0.50, and 1.00 FP/eye, same-model calibration shifted central recall +15.61, +28.56, and +39.54 pp via central FP shifts "
                "of +0.155, +0.296, and +0.583/eye (vs +9.69, +17.50, and +26.84 pp and +0.122, +0.220, and +0.422/eye relative to raw_td). "
                f"In external 1D Spectralis testing (Indiana, n = 40 eyes, 15 positive central regions across 9 eyes), raw_td detected 7/15 "
                f"({_pct(s3_iu['models']['raw_td']['central_recall_at_0.10_central_false_areas_per_eye'])}, cAUC "
                f"{s3_iu['models']['raw_td']['mean_central_per_zone_auc']:.3f}) vs calibrated_direct 4/15 "
                f"({_pct(s3_iu['models']['calibrated_direct']['central_recall_at_0.10_central_false_areas_per_eye'])}; -20.00 pp vs raw_td, 95% CI "
                f"-50.00 to +15.38), with wide uncertainty reflecting small sample size; repeat VFs numerically persisted on exact same adjacent pairs in "
                f"{s3_rep['7_to_90_days']['td']['central_regions_with_same_adjacent_points']}/{s3_rep['7_to_90_days']['td']['evaluable_central_low_regions']} "
                f"(7-90d, {s3_rep['7_to_90_days']['td']['index_eyes_with_central_low_region']} eyes) and "
                f"{s3_rep['7_to_180_days']['td']['central_regions_with_same_adjacent_points']}/{s3_rep['7_to_180_days']['td']['evaluable_central_low_regions']} "
                f"(7-180d, {s3_rep['7_to_180_days']['td']['index_eyes_with_central_low_region']} eyes) regions (Supplementary Table S3)."
            ),
        ],
        "3.3": [
            (
                f"Quadrupling circumpapillary ring resolution on identical Harvard splits yielded minimal difference at 0.10 "
                f"central FP/eye (4,000 eye bootstraps): 40-feature all_fine scored {_pct(s4['models']['all_fine']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                f"(95% CI {_ci_pct(s4['models']['all_fine']['central_recall_at_0.10_ci95'])}) versus 8-sector "
                f"{_pct(s4['models']['sector']['central_recall_at_0.10_central_false_areas_per_eye'])} (diff "
                f"{_pp(s4c['all_fine_minus_sector']['estimate'])} pp, 95% CI {_ci_pp(s4c['all_fine_minus_sector']['ci95'])}), leaving "
                "1,002/1,166 (85.9%) positive central regions jointly missed with alerts skewed toward upper_nasal_central (45.87%-46.48%). "
                "Adding 16 fine 22.5-deg angular residuals (sector24) changed recall by +0.34 pp (pointwise) and +0.26 pp (direct) on Harvard 997 eyes. "
                "On external Indiana Spectralis 768-point circle scans (n = 40 eyes, 15 positive central regions across 9 eyes), 8- vs 16-sector "
                f"empirical 0.10 cFP/eye recall was {iu8_pct} vs {iu8_pct} (pointwise diff 0.00 pp, imprecise 95% CI -7.14 to +29.41; mean cAUC "
                f"{r2b_iu['models']['sector24_pointwise']['mean_central_per_zone_auc']:.3f} vs "
                f"{r2b_iu['models']['sector8_pointwise']['mean_central_per_zone_auc']:.3f}) and "
                f"{_pct(r2b_iu['models']['sector8_direct']['central_recall_at_0.10_central_false_areas_per_eye'])} vs "
                f"{_pct(r2b_iu['models']['sector24_direct']['central_recall_at_0.10_central_false_areas_per_eye'])} "
                "(direct diff 0.00 pp vs sector8_direct, 95% CI -37.50 to +31.25; sector8_direct vs sector8_pointwise -20.00 pp, "
                "95% CI -50.00 to +22.73). Notably, equal empirical direct recall in Indiana (4/15 = 26.67%) coexisted with different "
                "transferred fixed-cutoff alert counts (3 TP / 4 FP [0.100 cFP/eye] for sector8_direct vs 2 TP / 2 FP [0.050 cFP/eye] for sector24_direct) (Table 4; Figure 2D)."
            ),
        ],
        "3.4": [
            (
                f"Standard rings covered only {_pct(cov['eval_mean_ring_valid_share'], 1)} of valid map pixels on Harvard-GF training "
                f"(72-dim wide-field polar {_pct(cov['eval_mean_fullpolar_valid_share'], 1)}; 2x32x32 CNN grid 100%). In exploratory reanalyses "
                f"on the same 997 eyes (4,000 bootstraps; Table 4), FullMapRNFLNet achieved {_pct(r2a['models']['cnn_seed0']['central_recall_at_0.10_central_false_areas_per_eye'])}, "
                f"{_pct(r2a['models']['cnn_seed1']['central_recall_at_0.10_central_false_areas_per_eye'])}, and "
                f"{_pct(r2a['models']['cnn_seed2']['central_recall_at_0.10_central_false_areas_per_eye'])} across three training seeds, with the 3-seed "
                f"ensemble reaching {_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_central_false_areas_per_eye'])} (95% CI "
                f"{_ci_pct(r2a['models']['cnn_ens3']['central_recall_at_0.10_ci95'])}; "
                f"{_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_diff'])} pp vs ring8_pointwise, 95% CI "
                f"{_ci_pp(r2a['contrasts']['cnn_ens3_minus_ring8_pointwise']['central_recall_0.10_ci95'])}; mean cAUC "
                f"{r2a['models']['cnn_ens3']['mean_central_per_zone_auc']:.3f} vs "
                f"{s5m['models']['ring8_pointwise']['mean_central_per_zone_auc']:.3f}; transferred fixed dev cutoff "
                f"{r2a['models']['cnn_ens3']['fixed_threshold_central_tp_regions']}/{s3['central_positives']} = "
                f"{_pct(r2a['models']['cnn_ens3']['fixed_threshold_central_recall'])} at "
                f"{r2a['models']['cnn_ens3']['fixed_threshold_central_fp_per_eye']:.3f} cFP/eye; all-8 recall at 0.50 FP/eye "
                f"{_pct(r2a['models']['cnn_ens3']['all_recall_at_0.50_false_areas_per_eye'])}). Compared against the stronger 8-sector comparator "
                f"(ring8_direct, 14.41%), seed-0 CNN recall differed by {_pp(s5_c_dir['central_recall_0.10_diff'])} pp (95% CI "
                f"{_ci_pp(s5_c_dir['central_recall_0.10_ci95'])}) while mean cAUC improved by {s5_c_dir['mean_central_auc_diff']:+.3f} "
                f"(95% CI {_ci_dec(s5_c_dir['mean_central_auc_ci95'])}). High-threshold alert concentration in upper_nasal_central fell from "
                f"{_pct(s5m['models']['ring8_pointwise']['quadrant_breakdown_at_emp_0.10']['upper_nasal_share_of_central_alerts'], 1)} "
                f"(ring8_pointwise) and 70.0% (ring8_direct) to {_pct(s5m['models']['fullmap_cnn_direct']['quadrant_breakdown_at_emp_0.10']['upper_nasal_share_of_central_alerts'], 1)} "
                f"(CNN seed 0) and {_pct(r2a['models']['cnn_ens3']['upper_nasal_share_of_central_alerts'], 1)} (3-seed ensemble) (Figure 2C)."
            ),
            (
                f"In perturbation ablations (Table 3; Figure 3), mask_only achieved near-chance mean cAUC ({s5m['models']['fullmap_cnn_mask_only']['mean_central_per_zone_auc']:.3f}, "
                f"within-eye {s5_rk['fullmap_cnn_mask_only']['mean_eye_concordance']*100:.2f}%), non-spatial 22-dim summary stats reached "
                f"{s5m['models']['fullmap_global_stats_direct']['mean_central_per_zone_auc']:.3f}, within-hemifield pixel scrambling scored "
                f"{s5m['models']['fullmap_cnn_hemifield_scrambled']['mean_central_per_zone_auc']:.3f}, and intact seed-0 CNN reached "
                f"{s5m['models']['fullmap_cnn_direct']['mean_central_per_zone_auc']:.3f} (+0.023 over scrambling, 95% CI "
                f"{_ci_dec(s5m['ablation_contrasts']['fullmap_cnn_direct_minus_fullmap_cnn_hemifield_scrambled']['mean_central_auc_ci95'])}). "
                f"Concentric occlusion of the 80-pixel inner rim (40 <= r < 55 px) reduced mean cAUC by "
                f"{-occ['r_40_55']['delta_mean_central_auc']:.3f} vs {-occ['r_55_85']['delta_mean_central_auc']:.3f} for the 276-pixel standard ring "
                f"(55 <= r < 85 px), vs {-occ['r_lt_40']['delta_mean_central_auc']:.3f} (r < 40) and {-occ['r_ge_85']['delta_mean_central_auc']:.3f} (r >= 85); "
                f"lower-half occlusion reduced upper_nasal_central AUC by {-occ['lower_half']['delta_per_zone_auc']['upper_nasal_central']:.3f}. "
                "Within mild (MD >= -6 dB, 466 eyes) and moderate (-12 <= MD < -6 dB, 315 eyes) strata, intact seed-0 CNN improved cAUC over ring8_pointwise "
                "(+0.078 [0.616 vs 0.538, 95% CI +0.015 to +0.143] and +0.053 [0.576 vs 0.523, +0.013 to +0.094]); both seed-0 CNN and the 3-seed ensemble "
                "shifted mild-stratum empirical 0.10/eye recall from 8.33% to 10.19% after OOF Platt scaling (vs 12.96% for ring8_pointwise). However, across 356 comparable eyes (1,202 pairs) containing both "
                f"positive and negative central quadrants, intact seed-0 CNN within-eye concordance ({_pct(s5_rk['fullmap_cnn_direct']['mean_eye_concordance'])}) "
                f"exceeded ring8_pointwise ({_pct(s5_rk['ring8_pointwise']['mean_eye_concordance'])}) numerically with an uncertain paired CI spanning zero (+1.12 pp, 95% CI "
                f"{_ci_pp(s5_rk_c['fullmap_cnn_direct_minus_ring8_pointwise']['mean_eye_concordance_diff_ci95'])}), and did not exceed ring8_direct "
                f"({_pct(s5_rk['ring8_direct']['mean_eye_concordance'])}; -0.47 pp, 95% CI "
                f"{_ci_pp(s5_rk_c['fullmap_cnn_direct_minus_ring8_direct']['mean_eye_concordance_diff_ci95'])}), global 22-dim stats "
                f"({_pct(s5_rk['fullmap_global_stats_direct']['mean_eye_concordance'])}; -1.38 pp, 95% CI "
                f"{_ci_pp(s5_rk_c['fullmap_cnn_direct_minus_fullmap_global_stats_direct']['mean_eye_concordance_diff_ci95'])}), or "
                f"hemifield-scrambled CNN ({_pct(s5_rk['fullmap_cnn_hemifield_scrambled']['mean_eye_concordance'])}; -0.54 pp, 95% CI "
                f"{_ci_pp(s5_rk_c['fullmap_cnn_direct_minus_fullmap_cnn_hemifield_scrambled']['mean_eye_concordance_diff_ci95'])}). "
                f"Illustrative cases (Figure 4) show within-cohort score percentiles for Case A ({sel[0]['case_id']}, MD {sel[0]['md_dB']:.2f} dB: "
                f"CNN {sel[0]['cnn_percentile']*100:.1f}% vs ring-8 {sel[0]['ring8_percentile']*100:.1f}%), Case B ({sel[1]['case_id']}: "
                f"{sel[1]['cnn_percentile']*100:.1f}% vs {sel[1]['ring8_percentile']*100:.1f}%), and shared miss Case C ({sel[2]['case_id']}: "
                f"{sel[2]['cnn_percentile']*100:.1f}% vs {sel[2]['ring8_percentile']*100:.1f}%)."
            ),
        ],
    }

    disc_paras = [
        [
            ("The primary validated contribution of this investigation is exposing how whole-field false-positive budgets distort perceived central 24-2 visual field localization from OCT RNFL thickness.", "plain"),
            ("10-14", "sup"),
            (" Already in our Stage 1 pilot, a non-topographic empirical MD reference comparator yielded lower pointwise MAE (4.78 vs 5.86 dB) yet collapsed to 44.8% (26.0/58) on severity-matched pair localization compared with 79.3% for 8-sector ridge. In held-out Stage 3 evaluation, the primary contrast (calibrated_direct minus raw_td) showed a -3.34 pp difference (95% CI -6.08 to +0.34), and calibrated_direct trailed uncalibrated direct_region (-4.63 pp, 95% CI -6.52 to -1.66) when central FP burden was fixed at 0.10/eye. Yet under a conventional 0.50 whole-field FP/eye budget, the exact same regional percentile calibration appeared to boost central recall by +28.56 pp relative to direct_region (+17.50 pp vs ridge) strictly by migrating central false alarms upward (+0.296/eye; +0.220/eye vs ridge) while sacrificing peripheral recall (-28.23 pp; -21.28 pp vs ridge). Parallel to free-response localization requirements in diagnostic imaging", "plain"),
            ("22", "sup"),
            (" and calibration warnings in clinical prediction modeling,", "plain"),
            ("25", "sup"),
            (" reporting separate central FP burden alongside transferred fixed thresholds is essential to prevent score-redistribution artifacts.", "plain"),
        ],
        [
            ("Held-out Stage 2 evaluation of population-averaged Jansonius bundle mapping (+0.18 pp overall vs straight-line geometry; 1/49 central-only discordant hits) and exploratory Stage 4 ring densification from 8 to 40 features (all_fine, +0.43 pp) failed to recover central sensitivity. Although external Indiana Spectralis transfer showed zero point change between 8 and 16 angular sectors (46.67% vs 46.67% pointwise; 26.67% vs 26.67% direct), the wide bootstrap CIs (-7.14 to +29.41 pp and -37.50 to +31.25 pp across 15 positive central regions in 9 eyes) render that 1D external comparison imprecise, and equal empirical direct recall coexisted with different transferred fixed-cutoff alert counts (3 TP / 4 FP [0.100 cFP/eye] vs 2 TP / 2 FP [0.050 cFP/eye]). Prior structure-function studies highlight wide inter-individual variability in fovea-to-Bruch's-membrane-opening (FoBMO) axis orientation, optic disc torsion, and axonal entry geometry,", "plain"),
            ("8,9,26,27", "sup"),
            (" which unaligned 1D peripapillary sectorizations cannot resolve.", "plain"),
        ],
        [
            ("In exploratory reanalyses reusing the 997 held-out eyes, expanding coverage from rings (28.8%) to full 2x32x32 disc-centered RNFL maps with FullMapRNFLNet raised empirical 0.10 cFP/eye recall to 17.07% across a 3-seed ensemble (+3.95 pp vs ridge; cAUC 0.706 vs 0.627), lowered upper_nasal_central alert skew from 97.6% (ridge) and 70.0% (direct logistic) to 44.5% (seed 0) and 47.7% (ensemble), and for seed-0 CNN improved cAUC inside mild (0.616 vs 0.538) and moderate (0.576 vs 0.523) disease, directionally consistent with wide-field OCT deep learning studies preserving 2D context.", "plain"),
            ("11,13-15", "sup"),
            (" Crucially, however, our evidence for genuine single-eye CNN spatial localization remains tempered: seed-0 recall differed modestly and non-significantly from uncalibrated 8-sector direct logistic (+1.97 pp, 95% CI -1.07 to +5.98), intact seed-0 CNN within-eye central 4-quadrant concordance (62.17%) had an uncertain paired difference versus pointwise ridge (61.05%; +1.12 pp, 95% CI -3.02 to +5.40) and did not exceed 8-sector direct logistic (62.64%) or 22 non-spatial summary features (63.55%), and the +0.023 cAUC increment over within-hemifield pixel scrambling (0.705 vs 0.682) is a modest spatial gain rather than proof of a clinical mechanism -- even though occlusion sensitivity concentrated along inner arcuate boundaries (40 <= r < 55 px) and opposing hemifields.", "plain"),
            ("5,6", "sup"),
        ],
        [
            ("With respect to data governance, our protocol illustrates both the necessity and the boundaries of post-hoc duplication screening across public glaucoma datasets.", "plain"),
            ("16,17,20", "sup"),
            (" The 22 published matches between Harvard-GDP and Harvard-GF validation were exact 52-point TD and MD duplicates,", "plain"),
            ("20", "sup"),
            (" justifying permanent exclusion of the GF validation partition. While GF adopts one-eye-per-subject sampling within release", "plain"),
            ("17", "sup"),
            (" and our automated match screen (exact 52-point TD matching plus same-sex/race, age <=1 year screening for near-matching VF or horizontally invariant 24x24 RNFL fingerprints) flagged 0 records between GF test/training and earlier splits, cross-release participant identifiers are absent. Therefore, same-patient or same-eye overlap at another visit across Harvard-GDP and Harvard-GF cannot be ruled out definitively; combining release-stratified 5-fold development, unrefitted cutoff transfer, eye-clustered inference,", "plain"),
            ("23", "sup"),
            (" and subitem-level TRIPOD+AI reporting (Supplementary Table S4)", "plain"),
            ("24", "sup"),
            (" remains essential.", "plain"),
        ],
        [
            ("Regarding clinical significance, central recall under fixed FP control remained low across all tested RNFL models: the 3-seed CNN ensemble reached 17.07% at the empirical 0.10 central FP/eye budget and 15.44% (180/1,166) at 0.080 central FP/eye with the transferred development cutoff, while within mild glaucoma (MD >= -6 dB, 466 eyes, 108 positive central regions) at empirical 0.10 central FP/eye, both seed-0 and 3-seed ensemble recall were 8.33% before and 10.19% after OOF Platt scaling (compared with 12.96% for ring8_pointwise), and within-eye ranking hovered near 62%. Prior functional studies established that 24-2 grids sparsely sample the central field and frequently miss early macular defects captured on 10-2 testing,", "plain"),
            ("1,3,4,28,29", "sup"),
            (" while wide-field volumetric OCT studies predicting 24-2 Pattern Deviation maps observed clearest advantages in peripheral zones and more advanced disease", "plain"),
            ("15", "sup"),
            (" and dedicated 10-2 threshold prediction studies relied on macular spectral-domain OCT ganglion cell and inner retinal layers.", "plain"),
            ("30", "sup"),
            (" Without paired macular ganglion cell-inner plexiform layer (GCIPL) scans or 10-2 ground truth in the present cohorts, no clinical triage policy can be validated here; our data show only that peripapillary and wide-field disc-centered RNFL thickness alone provides limited single-eye central localization.", "plain"),
        ],
        [
            ("Five limitations govern interpretation: (1) public Harvard RNFL releases lack cross-release participant linkage, verified right/left eye (OD/OS) laterality, and FoBMO axis alignment;", "plain"),
            ("18,19,27", "sup"),
            (" (2) external Indiana Spectralis data contain 1D circle scans only, leaving 2D CNN transfer unvalidated externally and yielding wide CIs across 9 central-positive eyes; (3) Stage 3 lacked an external pre-evaluation freeze/registration record, and exploratory Stages 4-6 reused the same 997 held-out eyes without multiplicity adjustment; (4) the Stage 3 endpoint relied on single-test 24-2 TD clusters rather than 10-2 confirmation (with small descriptive Indiana repeat-VF counts of 3 to 6 eyes); and (5) lacking macular GCIPL precluded testing combined macular-peripapillary models.", "plain"),
            ("29,30", "sup"),
            (" Prospective multi-center cohorts uniting FoBMO-aligned volumetric macular and peripapillary OCT with paired 10-2 perimetry are needed before clinical deployment.", "plain"),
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
        "3.2": "Stage 3: Held-Out Central Validation and Whole-Field FP Redistribution",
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
        "15. Wang D, Song D, Yang Z, et al. Pointwise prediction of pattern deviation probability maps from wide-field volumetric OCT scans. Ophthalmol Sci. Published online November 6, 2026:101462. doi:10.1016/j.xops.2026.101462",
        "16. Luo Y, Shi M, Tian Y, Elze T, Wang M. Harvard Glaucoma Detection and Progression: a multimodal multitask dataset and generalization-reinforced semi-supervised learning. In: Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV). 2023:20471-20482.",
        "17. Luo Y, Tian Y, Shi M, et al. Harvard Glaucoma Fairness: a retinal nerve disease dataset for fairness learning and fair identity normalization. IEEE Trans Med Imaging. 2024;43(7):2623-2633. doi:10.1109/TMI.2024.3377552",
        "18. Indiana University School of Optometry (Swanson Lab). Retinal NFL and Perimetry Data Overview (Circumpapillary RNFL and Humphrey Visual Fields). https://nflperim.iu.edu/s/nflperimetrydata/page/dataoverview. Accessed November 29, 2026.",
        "19. Ashimatey BS, King BJ, Swanson WH. Functional characteristics of glaucoma related arcuate defects seen on OCT en face visualisation of the retinal nerve fibre layer. Ophthalmic Physiol Opt. 2021;41(2):437-446. doi:10.1111/opo.12780",
        "20. Endo I, Fukuhara Y, Oka S. Implications of image-level duplication in public glaucoma datasets. JAMA Ophthalmol. Published online November 12, 2026. doi:10.1001/jamaophthalmol.2026.5155",
        "21. Platt JC. Probabilistic outputs for support vector machines and comparisons to regularized likelihood methods. In: Smola AJ, Bartlett P, Scholkopf B, Schuurmans D, eds. Advances in Large Margin Classifiers. Cambridge, MA: MIT Press; 1999:61-74.",
        "22. Chakraborty DP. A brief history of free-response receiver operating characteristic paradigm data analysis. Acad Radiol. 2013;20(7):915-919. doi:10.1016/j.acra.2013.03.001",
        "23. Ying GS, Maguire MG, Glynn RJ, Rosner BA. Tutorial on biostatistics: statistical analysis for correlated binary eye data. Ophthalmic Epidemiol. 2018;25(1):1-12. doi:10.1080/09286586.2017.1320413",
        "24. Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction models that use regression or machine learning methods. BMJ. 2024;385:e078378.",
        "25. Van Calster B, McLernon DJ, van Smeden M, et al. Calibration: the Achilles heel of predictive analytics. BMC Med. 2019;17(1):230. doi:10.1186/s12916-019-1466-7",
        "26. Denniss J, Turpin A, McKendrick AM. Relating optical coherence tomography to visual fields in glaucoma: structure-function mapping, limitations and future applications. Clin Exp Optom. 2019;102(3):291-299. doi:10.1111/cxo.12844",
        "27. Chauhan BC, Burgoyne CF. From clinical examination of the optic disc to clinical assessment of the optic nerve head: a paradigm change. Am J Ophthalmol. 2013;156(2):218-227.e2. doi:10.1016/j.ajo.2013.04.016",
        "28. Grillo LM, Wang DL, Ramachandran R, et al. The 24-2 visual field test misses central macular damage confirmed by the 10-2 visual field test and optical coherence tomography. Transl Vis Sci Technol. 2016;5(2):15. doi:10.1167/tvst.5.2.15",
        "29. Hood DC. Improving our understanding, and detection, of glaucomatous damage: an approach based upon optical coherence tomography (OCT). Prog Retin Eye Res. 2017;57:46-75. doi:10.1016/j.preteyeres.2016.12.002",
        "30. Hashimoto Y, Asaoka R, Kiwaki T, et al. Deep learning model to predict visual field in central 10\u00b0 from optical coherence tomography measurement in glaucoma. Br J Ophthalmol. 2021;105(4):507-513. doi:10.1136/bjophthalmol-2019-315600",
    ]
    for r in refs:
        body.append(_para(r, space_after=60, font_size_half_pt=22))
    body.append(_page_break())

    # Figure Legends
    body.append(_para("Figure Legends", style="Heading1"))
    legends = [
        ("Figure 1. Multi-center public cohort selection, cross-release match audit, and stage allocation (N = 1,888 quality-controlled [QC] eyes). ", "Harvard-GDP (n = 411 QC; Stage 1 used 410 = 245 dev + 165 holdout after 1 earlier technical-check exclusion; Stages 2-6 used all 411), Harvard-GF test (489 glaucoma -> n = 440 QC; 200x200 maps verified by cyclic redundancy check [CRC] ZIP extraction), and Harvard-GF training (1,083 glaucoma -> n = 997 QC) underwent automated exact serialized 52-point Total Deviation (TD) and demographic-gated near-match visual field (VF) or horizontally invariant 24x24 retinal nerve fiber layer (RNFL) fingerprint screening against earlier Harvard pools (1,000-record GDP; 1,489-record GDP + GF test; permanently withholding the 300-subject GF validation split due to 22 published exact 52-point TD and Mean Deviation [MD] matches with GDP) followed by 2D optic disc-center and 32-subsector ring QC. External Indiana University Nerve Fiber Layer Perimetry (77 adult primary glaucoma or glaucoma suspect [PWG] subjects -> n = 40 paired eyes; 40/40 complete index Pattern Deviation [PD], 14/15 TD-positive central regions also PD-positive) underwent separate 768-point Spectralis circle-scan quality (>=20), diameter (3.3-3.7 mm), SITA-Standard VF reliability, <=90-day pairing, one-eye-per-subject, and right/left eye (OD/OS) laterality QC against vendor 6-sector averages. Combined Harvard records formed a release-stratified 5-fold cross-validation (CV) development cohort (n = 851 eyes; 973 positive central regions across 420 eyes; fold-training scaling/L2 tuning, inner-training CNN normalization/inner-validation early stopping, and out-of-fold [OOF] percentile/Platt calibration), retrospective held-out Stage 3 validation (n = 997 eyes; 0.10 central false-positive [FP] regions per eye and descriptive 0.25-1.00 whole-field follow-up, followed by exploratory Stages 4-6 reanalyses), and external Spectralis transfer (n = 40 eyes, 15 positive central regions across 9 eyes). OCT, optical coherence tomography."),
        ("Figure 2. Same-model calibration reversal, matched 0.10 central FP/eye progression, quadrant alert balance, and multi-seed / cross-device robustness. ", "(A) Direct same-model comparison (calibrated_direct minus direct_region) demonstrates evaluation-budget reversal: under descriptive whole-field FP budgets (0.25, 0.50, 1.00 FP/eye), regional percentile calibration produced apparent central recall gains (+15.6, +28.6 [0.6% -> 29.2%], +39.5 percentage points [pp]; corresponding to +9.7, +17.5, +26.8 pp vs ridge) strictly by shifting central FP burden upward (+0.15, +0.30, +0.58 cFP/eye) while losing peripheral recall (-18.9, -28.2, -39.7 pp); across the dashed divider at matched 0.10 cFP/eye, the exact same calibration reduced same-model central recall by -4.6 pp (14.4% -> 9.8%, 95% confidence interval [CI] -6.5 to -1.7 pp). (B) Matched at the empirical 0.10 cFP/eye operating point on 997 held-out eyes, calibrated direct logistic (9.78%) trailed direct logistic (14.41%) and pointwise ridge (13.12%), ring density expansion (40-feature ring, 13.55%) changed recall minimally, and the exploratory 3-seed two-dimensional (2D) convolutional neural network (CNN) ensemble achieved 17.07% (+3.95 pp vs ridge, 95% CI +1.31 to +7.70 pp; seed 0 vs direct logistic +1.97 pp, 95% CI -1.07 to +5.98 pp). (C) Alert concentration in upper_nasal_central dropped from 97.6% (ring-8 pointwise) and 70.0% (ring-8 direct) to 44.5% (2D CNN seed 0). (D) Three-seed CNN training variability and out-of-fold (OOF) Platt calibration on Harvard (n = 997) alongside imprecise 1D 8- vs 16-sector Spectralis transfer on Indiana eyes (n = 40; 46.67% vs 46.67% pointwise, 95% CI -7.14 to +29.41 pp; 26.67% vs 26.67% direct, 95% CI -37.50 to +31.25 pp). cFP, central false-positive regions; Expl., exploratory; MD, Mean Deviation; TD, Total Deviation; UN, upper_nasal_central."),
        ("Figure 3. Exploratory CNN perturbation ablations, spatial occlusion, and within-severity Mean Deviation (MD) discrimination on held-out Harvard-GF training (n = 997 eyes). ", "(A) Mean central 4-zone area under the receiver operating characteristic curve (AUC, 95% confidence interval [CI]): valid-pixel mask-only input achieved 0.512, 22 non-spatial summary stats reached 0.638, within-hemifield pixel scrambling scored 0.682, intact seed-0 CNN reached 0.705 (+0.023 vs scrambling, 95% CI +0.003 to +0.042), and the 3-seed ensemble reached 0.706. (B) Occluding the inner peripapillary rim (40 <= r < 55 px, 80 pixels) degraded mean central AUC (-0.045) comparably to the 276-pixel standard ring (55 <= r < 85 px, -0.046), while inferior retinal occlusion reduced opposing upper_nasal_central AUC by -0.292. (C) FullMapRNFLNet (seed 0) improved mean central AUC over ring-8 pointwise Total Deviation (TD) ridge inside mild (MD >= -6 dB: 0.616 vs 0.538, +0.078) and moderate (-12 <= MD < -6 dB: 0.576 vs 0.523, +0.053) strata. CNN, convolutional neural network; RNFL, retinal nerve fiber layer."),
        ("Figure 4. Representative single-eye held-out cases illustrating disc-centered retinal nerve fiber layer (RNFL) thickness maps (Column A), 5-fold sliding 5x5-patch convolutional neural network (CNN) occlusion sensitivity (Column B, delta logit on target central zone), and measured 24-2 Total Deviation (TD) maps (Column C, dashed blue circle r <= 12 deg excluding (+-9, +-9) deg, orange outline target zone) with within-cohort score percentiles. ", f"Row A ({sel[0]['case_id']}, mild Mean Deviation [MD] {sel[0]['md_dB']:.2f} dB, {sel[0]['target_central_zone']}): within-cohort CNN score percentile {sel[0]['cnn_percentile']*100:.1f}% (above 0.10 central false-positive/eye threshold) vs ring-8 {sel[0]['ring8_percentile']*100:.1f}%. Row B ({sel[1]['case_id']}, {sel[1]['target_central_zone']}): CNN score percentile {sel[1]['cnn_percentile']*100:.1f}% vs ring-8 {sel[1]['ring8_percentile']*100:.1f}%. Row C ({sel[2]['case_id']}, MD {sel[2]['md_dB']:.2f} dB, {sel[2]['target_central_zone']}): illustrative shared miss (CNN {sel[2]['cnn_percentile']*100:.1f}%, ring-8 {sel[2]['ring8_percentile']*100:.1f}%)."),
    ]
    for title_part, desc_part in legends:
        body.append(_rich_para([(title_part, "bold"), (desc_part, "plain")]))
    body.append(_page_break())

    # Editable Tables 1-4
    body.append(_para("Table 1. Multi-Center Public Cohort Eligibility, Automated Exact- and Near-Match Screening, and Analytical Roles", style="Caption"))
    t1_h = ["Public Cohort", "Structural & VF Modalities", "Candidate", "Match Screen", "QC Excl.", "Analyzed", "Analytical Role"]
    t1_r = [
        ["Harvard-GDP", "225x225 RNFL; 24-2 52-pt TD, MD", "443 (1,000 pool)", "Ref. pool", "32 (14 disc+18 ring)", "411 (410 S1)", "Stage 1 (410); Stages 2-6 dev (411)"],
        ["Harvard-GF (test)", "200x200 RNFL; 24-2 52-pt TD, MD", "489 glaucoma", "0 flagged vs GDP", "49 (17 disc+32 ring)", "440", "Stage 2 eval -> Stages 3-6 dev (851)"],
        ["Harvard-GF (training)", "200x200 RNFL; 24-2 52-pt TD, MD", "1,083 glaucoma", "0 flagged vs 1,489", "86 (23 disc+63 ring)", "997", "Stage 3 Held-Out; Expl. Stages 4-6"],
        ["Indiana NFL Perimetry", "Spectralis 768-pt ring; 24-2 TD/PD", "77 adult PWG", "Ext. center", "Same-eye/>90d/qual QC (37)", "40", "External 1D transfer (15 cPos/9 eyes; 40/40 PD) & repeat VF"],
    ]
    body.append(_three_line_table(t1_h, t1_r, [1450, 2100, 1120, 880, 1450, 780, 1580]))
    body.append(_para("Abbreviations: cPos, positive central regions; Dev., development cohort; Ext., external independent clinical center; MD, Mean Deviation; OCT, optical coherence tomography; PD, Pattern Deviation; PWG, primary glaucoma or glaucoma suspect; QC, quality control; Ref., reference pool; RNFL, retinal nerve fiber layer; S1, Stage 1 (excluding 1 technical-check eye, data_0762); TD, Total Deviation; VF, visual field. Automated Harvard match screening checked exact serialized 52-pt TD equality against the earlier reference pool (and within-split) plus demographic-gated (same sex/race, age <=1 yr) reference-pool matching for near-matching VF or 24x24 RNFL fingerprints up to horizontal reflection; the 300-subject Harvard-GF validation split (176 glaucoma) was permanently withheld due to 22 published exact 52-pt TD/MD matches with GDP. Without cross-release participant IDs, cross-visit same-patient overlap cannot be ruled out.", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 2. Stage 3 Held-Out Central Localization and Descriptive Whole-Field False-Positive Redistribution (n = 997 Held-Out Eyes; 1,166 Positive Central Regions Across 492 Eyes)", style="Caption"))
    t2_h = ["8-Sector Model (997 Eyes)", "Emp. 0.10 cFP/eye Recall", "Transferred Dev Cutoff (Recall / cFP/eye)", "Descr. 0.50 Whole: Central (Recall / cFP/eye)", "Descr. 0.50 Whole: Periph.", "Central-Only (76) / Bal. Acc."]
    w_ord = s3["within_eye_central_vs_peripheral"]["models"]
    t2_r = []
    for k, lbl in [
        ("raw_td", "raw_td (Pointwise ridge)"),
        ("calibrated_td", "calibrated_td"),
        ("direct_region", "direct_region (Uncal. logit)"),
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
    body.append(_three_line_table(t2_h, t2_r, [2020, 1240, 1620, 1850, 1100, 1530]))
    body.append(_para("Abbreviations: Bal. Acc., balanced discordant accuracy; cFP/eye, central false-positive regions per eye across the 4 radial <=12 deg zones; CI, confidence interval; Descr., descriptive follow-up; Emp., evaluation-derived interpolated free-response receiver operating characteristic (FROC) operating point; FP, false-positive; OCT, optical coherence tomography; Periph., peripheral; pp, percentage points; TD, Total Deviation; Uncal., uncalibrated. Primary Stage 3 contrast calibrated_direct minus raw_td = -3.34 pp (95% CI -6.08 to +0.34, 2,000 eye resamples); same-model calibration contrast calibrated_direct minus direct_region = -4.63 pp (95% CI -6.52 to -1.66) at 0.10 cFP/eye vs +28.56 pp (95% CI +24.38 to +32.84) at 0.50 whole-field FP/eye (4,000 resamples). Transferred Dev Cutoff applies fixed 851-eye development 0.10 cFP/eye cutoffs without validation tuning.", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 3. Exploratory Wide-Field 2D CNN and Perturbation Ablations on Reused Held-Out Harvard-GF Eyes (n = 997)", style="Caption"))
    t3_h = ["Model Arm (Exploratory Reanalysis)", "Mean cAUC (95% CI)", "Emp. 0.10 cFP/eye Recall (95% CI)", "UN_central Share", "0.50 Whole (All / Cent. / Periph.)", "Within-Eye Rank"]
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
    body.append(_para("Abbreviations: 2D, two-dimensional; cAUC, mean central 4-zone area under the receiver operating characteristic curve; cFP/eye, central false-positive regions per eye; CI, confidence interval (4,000 eye-clustered bootstraps); CNN, convolutional neural network; Emp., interpolated free-response receiver operating characteristic (FROC) operating point; FP, false-positive; Periph., peripheral; pp, percentage points; TD, Total Deviation; UN_central Share, proportion of central alerts at empirical 0.10 cFP/eye in upper_nasal_central. Seed-0 CNN vs ring-8 direct logit: +1.97 pp recall (95% CI -1.07 to +5.98), +0.059 cAUC (95% CI +0.036 to +0.082). Within-Eye Rank across 356 mixed eyes (1,202 pairs): intact seed-0 CNN vs ring-8 pointwise +1.12 pp (-3.02 to +5.40), vs ring-8 direct -0.47 pp (-4.27 to +3.50), vs global 22 stats -1.38 pp (-5.47 to +2.64).", font_size_half_pt=19, space_before=80))
    body.append(_page_break())

    body.append(_para("Table 4. Multi-Seed 2D CNN Variability, OOF Platt Scaling (Harvard n = 997), and External 16-Sector Transfer (Indiana n = 40)", style="Caption"))
    t4_h = ["Cohort & Model Arm", "Emp. 0.10 cFP/eye Recall (95% CI)", "Paired Diff vs Explicit Comparator (95% CI)", "Mean cAUC", "UN Share", "Transferred Dev Cutoff (TP/FP, cFP/eye)"]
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
            "Reference (HV)"
            if key == "ring8_pointwise"
            else f"{_pp(r2a['contrasts'][f'{key}_minus_ring8_pointwise']['central_recall_0.10_diff'])} pp vs ring8_pt ({_ci_pp(r2a['contrasts'][f'{key}_minus_ring8_pointwise']['central_recall_0.10_ci95'])})"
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
        ("sector8_pointwise", "IU 40: sector8_pointwise", "Reference (IU pw)"),
        ("sector24_pointwise", "IU 40: sector24_pointwise (8+16)", f"{_pp(r2b_iu['contrasts']['sector24_pointwise_minus_sector8_pointwise']['central_recall_0.10_diff'])} pp vs sec8_pw ({_ci_pp(r2b_iu['contrasts']['sector24_pointwise_minus_sector8_pointwise']['central_recall_0.10_ci95'])})"),
        ("sector8_direct", "IU 40: sector8_direct", f"{_pp(r2b_iu['contrasts']['sector8_direct_minus_sector8_pointwise']['central_recall_0.10_diff'])} pp vs sec8_pw ({_ci_pp(r2b_iu['contrasts']['sector8_direct_minus_sector8_pointwise']['central_recall_0.10_ci95'])})"),
        ("sector24_direct", "IU 40: sector24_direct (8+16)", f"{_pp(r2b_iu['contrasts']['sector24_direct_minus_sector8_direct']['central_recall_0.10_diff'])} pp vs sec8_dir ({_ci_pp(r2b_iu['contrasts']['sector24_direct_minus_sector8_direct']['central_recall_0.10_ci95'])})"),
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
    body.append(_three_line_table(t4_h, t4_r, [1950, 1780, 2220, 760, 880, 1770]))
    body.append(_para("Abbreviations: 2D, two-dimensional; cAUC, mean central 4-zone area under the receiver operating characteristic curve; cFP/eye, central false-positive regions per eye; CI, confidence interval (4,000 eye-clustered bootstraps); CNN, convolutional neural network; Dev, 851-eye development cohort; Emp., evaluation-label interpolated free-response receiver operating characteristic (FROC) operating point; FP, false-positive regions; HV, Harvard-GF training (997 eyes, 1,166 positive central regions); IU, Indiana University (40 eyes, 15 positive central regions across 9 eyes); OOF, out-of-fold; pp, percentage points; ring8_pt / sec8_pw / sec8_dir, respective 8-sector comparators; TP, true-positive regions; UN, upper_nasal_central.", font_size_half_pt=19, space_before=80))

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
        _para("Supplementary Table S1. External Public Glaucoma OCT-Visual Field Database Eligibility and Cross-Release Match Audit", style="Caption"),
    ]
    ts1_h = ["Dataset", "Released Modalities", "Coverage & Match Screen", "Decision"]
    ts1_r = [
        ["Harvard-GDP", "225x225 RNFL; HFA 24-2 TD/MD", "1,000 pool (443 glaucoma; 411 QC; 410 Stage 1)", "Included: Stage 1 + Dev + Match Ref."],
        ["Harvard-GF (test)", "200x200 RNFL; HFA 24-2 TD/MD", "489 glaucoma; 0 flagged by TD/near-match screen vs GDP (440 QC)", "Included: Stage 2 & Dev"],
        ["Harvard-GF (training)", "200x200 RNFL; 24-2 TD/MD", "1,083 glaucoma; 0 flagged by TD/near-match screen vs 1,489 (997 QC)", "Included: Retrospective held-out Stage 3"],
        ["Harvard-GF (validation)", "200x200 RNFL; 24-2 TD/MD", "300 pool (176 glaucoma); 22 published exact 52-pt TD/MD matches with GDP", "Excluded permanently"],
        ["Indiana NFL Perimetry", "Spectralis 768-pt + 24-2 TD/PD", "77 adult PWG -> 40 paired eyes (<=90d; 40/40 PD; 15 cPos/9 eyes, 14/15 PD+)", "Included: External 1D + repeat VF"],
        ["GRAPE (ZJU-2)", "Cirrus 5 global means + Octopus G1", "Lacks 8/16/2D OCT & HFA 24-2 grid", "Excluded"],
        ["UWHVF", "28,943 HFA 24-2 VFs", "No paired OCT scans", "Excluded"],
        ["HYGD / REFUGE / OCTID", "Fundus photo or categorical OCT", "No paired pointwise 24-2 TD matrices", "Excluded"],
    ]
    body.append(_three_line_table(ts1_h, ts1_r, [1900, 2600, 2700, 2160]))
    body.append(_para("Abbreviations: cPos, positive central regions; Dev, development cohort; GDP, Glaucoma Detection and Progression; GF, Glaucoma Fairness; HFA, Humphrey Field Analyzer; MD, Mean Deviation; NFL, nerve fiber layer; OCT, optical coherence tomography; PD, Pattern Deviation; PD+, also positive under the identical PD cluster criterion; PWG, primary glaucoma or glaucoma suspect; QC, quality control; Ref., reference pool; RNFL, retinal nerve fiber layer; TD, Total Deviation; VF, visual field. Automated Harvard match screening checked exact serialized 52-point TD equality (against the reference pool and within the candidate GF split) and demographic-gated reference-pool pairs (same sex/race, <=1 year age) for near-matching VF (|dMD| <= 0.5 dB, mean|dTD| <= 1.0 dB, r >= 0.97) or similar 24x24 RNFL fingerprints up to horizontal reflection (>=320 valid pixels, mean|diff| <= 6.0, r >= 0.985). Cross-release participant IDs are absent across Harvard releases, so cross-visit same-patient overlap cannot be ruled out. Indiana underwent independent 768-point Spectralis circle-scan and visual-field QC.", font_size_half_pt=18, space_before=60))

    body.append(_para("Supplementary Table S2. Detailed Metrics for Stage 1 Severity-Matched Pilot (n = 58 Pairs, 410 Eyes) and Stage 2 Anatomical Bundle Contrast (n = 440 Eyes)", style="Caption", space_before=240))
    ts2_h = ["Stage / Model", "Primary Metric", "Pointwise MAE (dB) / Aux", "Contrast (95% CI)"]
    ts2_r = [
        ["Stage 1: sector (8 coarse)", "46/58 pairs (79.3%)", "MAE 5.86 dB", "Reference (20,000 pair resamples)"],
        ["Stage 1: local (8 + 32 res)", "42/58 pairs (72.4%)", "MAE 6.10 dB", "-6.9 pp (-19.0 to +5.2)"],
        ["Stage 1: shuffled_local / md_ref", "74.1% / 44.8% (24 wins, 4 ties = 26.0/58)", "md_ref uses measured MD (MAE 4.78 dB)", "Random order vs severity template"],
        ["Stage 2: Jansonius anatomy", "34.69% @ 0.50 FP/eye", "Central 11.11%; MAE 6.11 dB", "vs geometry: +0.18 pp (-1.19 to +1.48, 2k boot)"],
        ["Stage 2: straight geometry", "34.50% @ 0.50 FP/eye", "Central 10.92%", "49 central-only discordant: 1/49 hit"],
        ["Stage 2: wrong_map / sector / all_fine", "34.87% / 33.58% / 35.18%", "global_oct 31.18%; pos 30.10%", "50.3% balanced accuracy vs 91.6% ordinary accuracy"],
    ]
    body.append(_three_line_table(ts2_h, ts2_r, [2550, 2150, 2250, 2410]))
    body.append(_para("Abbreviations: 2k boot, 2,000 eye-clustered bootstrap resamples; Aux, auxiliary metric; CI, confidence interval; FP, false-positive regions; MAE, mean absolute error; MD, Mean Deviation; md_ref, measured-MD reference comparator; OCT, optical coherence tomography; pos, position_only baseline; pp, percentage points; res, 32 local ring residuals.", font_size_half_pt=18, space_before=60))

    body.append(_para("Supplementary Table S3. Indiana External Repeat Visual Field Numerical Reproducibility (Descriptive)", style="Caption", space_before=240))
    ts3_h = ["Repeat Window", "Eyes Completing Repeat", "Index Positive Central Eyes", "Central TD+ Exact Pair Repro", "Concurrent PD Agreement"]
    ts3_r = [
        ["7-90 Days", "7 eyes", "3 eyes (6 regions)", "6 / 6 (100%)", "4 / 6"],
        ["7-180 Days", "17 eyes", "6 eyes (10 regions)", "10 / 10 (100%)", "8 / 10"],
    ]
    body.append(_three_line_table(ts3_h, ts3_r, [1600, 1900, 1900, 2100, 1860]))
    body.append(_para("Abbreviations: PD, Pattern Deviation; Repro, exact adjacent-pair reproducibility of the index cluster on repeat testing; TD+, central zone positive by Total Deviation cluster criterion (TD <= -6 dB). All 40/40 analyzed index Indiana eyes had complete baseline PD (14/15 index TD+ central regions also met the PD cluster criterion).", font_size_half_pt=18, space_before=60))
    body.append(_page_break())

    body.append(_para("Supplementary Table S4. Official BMJ 2024 TRIPOD+AI Subitem-Level Reporting Checklist", style="Caption"))
    ts4_h = ["Subitem", "Official Topic", "Manuscript Location & Exact Reporting Status"]
    ts4_r = [
        ["1", "Title", "Title Page: Identifies development and evaluation of OCT RNFL prediction of central 24-2 VF defects (136 chars <= 150)."],
        ["2", "Abstract", "Page 2: 5-part structured TVST abstract (<250 words), defines AUC & CI, specifies models/operating points, includes Translational Relevance."],
        ["3a", "Background: Rationale & context", "Introduction P1-P3: Reviews 24-2 6-deg undersampling, RGC macular trajectory asymmetry, severity confounding, and FP redistribution."],
        ["3b", "Background: Target population & purpose", "Introduction P1-P4: Glaucoma suspects/patients receiving OCT & 24-2 perimetry; research evaluation only, not screening or triage deployment."],
        ["3c", "Background: Sociodemographic inequalities", "Not reported in Introduction: Harvard and Indiana releases include demographics (age/sex/race/ethnicity), whereas sociodemographic inequalities were not reviewed (Discussion P6 limitation)."],
        ["4", "Objectives", "Introduction P4: Separates Stage 1 pair pilot (n=410), Stage 2 Jansonius bundle projection (n=440), Stage 3 held-out localization & FP calibration (n=997) + Indiana transfer (n=40), & exploratory Stages 4-6."],
        ["5a", "Data sources & representativeness", "Methods 2.1, Table 1, Table S1: Harvard-GDP, Harvard-GF test/training, Indiana Spectralis; other public cohorts excluded with reasons."],
        ["5b", "Data sources: Dates of accrual", "Methods 2.1: Harvard source papers report 2010-2021 clinical testing; individual calendar dates are absent from Harvard files, and Indiana releases relative study-day offsets only."],
        ["6a", "Participants: Setting & centers", "Methods 2.1: Tertiary ophthalmic clinics (Mass Eye and Ear Harvard-GDP/GF; Indiana University School of Optometry cohort)."],
        ["6b", "Participants: Eligibility criteria", "Methods 2.1, Fig 1, Table 1: Glaucoma subsets, Indiana <=90d pairing & SS 24-2/qual QC, Harvard disc/ring QC, & permanent 300-subject GF validation exclusion (22 TD/MD matches)."],
        ["6c", "Participants: Treatments received", "Methods 2.1: Routine clinical glaucoma care cohorts; medication, laser, or surgical treatment histories are absent from source public releases."],
        ["7", "Data preparation", "Methods 2.1-2.2: Harvard 2D disc/ring QC, Indiana 768-pt circle & 6-sector OD/OS check (0.25/0.23 um), fold-train linear scaling & inner-train 2x32x32 CNN scaling; demographic QC parity not evaluated."],
        ["8a", "Outcome: Definition & timing", "Methods 2.2: 8 zones (4 r <= 12 deg [3/quadrant, 4 paracentral (+-3,+-3)], 4 r > 12 deg [11 nasal, 9 temporal/hemifield]); >=2 adj. points from qualifying >=3-pt 6-deg hemifield TD <= -6 dB cluster."],
        ["8b", "Outcome: Assessor qualifications", "Not applicable: HFA 24-2 / Indiana perimetric TD-PD matrices are automated instrument outputs without subjective manual grading (Methods 2.2)."],
        ["8c", "Outcome: Blinding of assessment", "Methods 2.2: Automated programmatic outcome ascertainment directly from instrument 24-2 TD vectors without subjective grading or access to OCT predictor values."],
        ["9a", "Predictors: Choice & pre-selection", "Methods 2.2: Literature-guided circumpapillary 8/16/40 sectors + 2D RNFL maps; md_reference in Stage 1 explicitly disclosed as measured-MD reference."],
        ["9b", "Predictors: Definitions, timing & blinding", "Methods 2.2: Cirrus 225x225/200x200 RNFL & Spectralis 768-pt RNFL (<=90d Indiana pairing), computed algorithmically blinded to VF labels."],
        ["9c", "Predictors: Assessor qualifications", "Not applicable: Automated OCT RNFL segmentation maps and Python extraction without manual grader interpretation (Methods 2.2)."],
        ["10", "Sample size", "Methods 2.1, Table 1: Dev 851 (973 cPos/420), Stage 3 997 (1,166 cPos/492), Indiana 40 (15 cPos/9); no a priori sample size calculation."],
        ["11", "Missing data", "Methods 2.1-2.2, Table 1: Complete-case exclusion for failed OCT/VF QC or >90d gap; all 40/40 analyzed Indiana eyes had complete index PD (14/15 TD+ also PD+); CNN channel-1 mask preserves corners without imputation."],
        ["12a", "Analytical methods: Partitioning & CV", "Methods 2.1-2.3, Fig 1: Stage 1 (245 GDP dev -> 165 holdout), Stage 2 (411 GDP train -> 440 GF test), Stages 3-6 (merged 851-eye release-stratified 5-fold CV, SEED=20261129, 85%/15% inner CNN train/val splits -> 997 GF train & 40 Indiana)."],
        ["12b", "Analytical methods: Predictor handling", "Methods 2.2: Fold-train z-score scaling for linear sectors; outer-fold inner-train valid-pixel z-scoring (ch 0) + binary valid mask (ch 1) for 2D CNN; no splines used."],
        ["12c", "Analytical methods: Model building & tuning", "Methods 2.2: Ridge (scipy.linalg.solve, alpha=100; Stage 4 local_penalty=64), SciPy L-BFGS-B L2 logistic (OOF-selected alpha=0.1 in Stage 3), FullMapRNFLNet seeds 20261129, 20261130, 20261201 with inner-val AUC early stopping; OOF percentile & Platt calibration."],
        ["12d", "Analytical methods: Cluster heterogeneity", "Methods 2.1 & 2.3: 1 eye/subject within GF & Indiana; cross-device transfer checked on Indiana 1D; mixed-effects random intercepts not fitted."],
        ["12e", "Analytical methods: Performance metrics", "Methods 2.3: cAUC, macroAUC, recall at empirical 0.10 cFP/eye, transferred dev cutoffs, descriptive 0.50 wFP/eye, concordance, 20k/2k/4k boots."],
        ["12f", "Analytical methods: Model updating", "None following evaluation: Regional percentile and OOF Platt calibrations were pre-evaluation development variants (n=851); no post-evaluation model updating was performed (Methods 2.2-2.3)."],
        ["12g", "Analytical methods: Prediction calculation", "Methods 2.2 & src/octvf/models.py: Predictions computed via archived NumPy/SciPy linear/logistic matrix routines and 5-fold averaged PyTorch FullMapRNFLNet forward passes."],
        ["13", "Class imbalance methods", "None: No synthetic oversampling, undersampling, or class-reweighting methods were applied during training (Methods 2.2; fixed 0.10 cFP/eye operating points and balanced accuracy are evaluation metrics)."],
        ["14", "Fairness approaches", "None: No demographic fairness constraints or subgroup fairness recalibrations were applied (Methods 2.2; quadrant alert concentration and MD strata are evaluation checks)."],
        ["15", "Model output", "Methods 2.3 & Tables 2-4: Continuous scores, OOF Platt probabilities, fixed dev cutoffs, & empirical 0.10 cFP/eye thresholds kept distinct; no triage rule."],
        ["16", "Development vs evaluation data differences", "Methods 2.1, Table 1: Eye-level central-defect prevalence (49.4% [420/851] dev vs 49.3% [492/997] Stage 3 vs 22.5% [9/40] Indiana), positive regions (973, 1,166, 15), OCT format (225x225/200x200 2D vs 768-pt 1D), & OD/OS availability compared."],
        ["17", "Ethical approval", "Methods 2.1: Harvard-GDP & Harvard-GF approved by Mass Eye and Ear IRB with waiver of informed consent (2010-2021, Refs 16-17); Indiana approved by Indiana Univ. IRB with written informed consent (Refs 18-19, Ophthalmic Physiol Opt. 2021); secondary analysis of public de-identified data required no separate IRB review."],
        ["18a", "Open science: Funding", "Title Page & Acknowledgments: Dedicated Funding / Grant Support disclosure placeholder to be completed prior to journal submission."],
        ["18b", "Open science: Conflicts of interest", "Title Page & Acknowledgments: Individual author ARVO Commercial Relationships Disclosures placeholder to be completed prior to submission."],
        ["18c", "Open science: Protocol", "Methods 2.3 & docs/STUDY_PROTOCOL.md: Protocol archived retrospectively in repo; no external pre-evaluation timestamped freeze record exists."],
        ["18d", "Open science: Registration", "Methods 2.3: Explicitly disclosed as unregistered retrospective secondary analysis (not registered on ClinicalTrials.gov, OSF, etc.)."],
        ["18e", "Open science: Data sharing", "Title Page & data/README.md: Public dataset retrieval instructions/scripts and cross-release match-screening audit archived on GitHub."],
        ["18f", "Open science: Code sharing", f"Title Page & Methods 2.3: Complete MIT-licensed codebase including vs-ridge and same-model redistribution routines (experiments/04_stage3_central_localization.py) and master audit (experiments/09_audit_all_stages.py) at {REPO_URL}."],
        ["19", "Patient & public involvement", "Methods 2.1: Explicitly reported as None (retrospective secondary analysis without patient or public involvement in design, conduct, or reporting)."],
        ["20a", "Participants (Results): Flow diagram", "Partial: Public-archive-to-analysis flow (1,000 GDP, 489 GF test, 1,083 GF train, 77 Indiana PWG -> 1,888 analyzed eyes) reported (Fig 1, Table 1, Table S1); pre-archive clinic screening counts unavailable."],
        ["20b", "Participants (Results): Characteristics", "Partial: Sample sizes, event counts, Stage 3 MD strata (466/315/216), and Indiana gaps (median 5d, 40/40 PD) reported; cohort demographic & continuous predictor tables not reported."],
        ["20c", "Participants (Results): Dev vs eval compare", "Partial: Eye-level (49.4% vs 49.3% vs 22.5%) and region-level event rates and OCT formats compared (Table 1); demographic and continuous predictor distributions across splits not tabulated."],
        ["21", "Model development (Results)", "Methods 2.1, Results 3.1-3.4, Tables 1-4: Sample & event counts per analysis -- Stage 1 (245 dev, 165 holdout/58 pairs); Stage 2 (411 train, 440 eval/1,626 pos); Dev CV (851 eyes, 973 cPos/420 eyes); Stage 3 & Stages 4-6 (997 eyes, 1,166 cPos/492 eyes; 356 mixed eyes/1,202 pairs); Indiana (40 eyes, 15 cPos/9 eyes)."],
        ["22", "Model specification", "Methods 2.2 & src/octvf/models.py: Exact CNN architecture (2->16->32->32, AdaptiveAvgPool(4,4), Dropout 0.35, Linear(512,8)), seeds 20261129-20261201, and ridge/logistic specs."],
        ["23a", "Model performance: Estimates & CIs", "Partial: Overall recall, cAUC, transferred cutoffs, within-eye concordance, and MD-stratum cAUC contrasts include 95% CIs (Tables 2-4); mild-stratum 0.10 cFP/eye recall reported without CIs and demographic subgroup metrics not evaluated."],
        ["23b", "Model performance: Site/device heterogeneity", "External evaluation performance across an independent center/scanner reported on Indiana Spectralis 1D (n=40, Table 4, wide CIs); external 2D CNN site evaluation and within-Harvard site clustering not assessed."],
        ["24", "Model updating (Results)", "Not performed: No post-evaluation model updating or recalibration followed Stage 3 or Indiana evaluation (Tables 2 & 4 compare pre-evaluation dev-fitted calibration arms)."],
        ["25", "Interpretation", "Discussion P1-P5: Separates validated whole-field FP-redistribution artifact from modest exploratory 2D CNN spatial gains & uncertain ~62% concordance."],
        ["26", "Limitations", "Discussion P4 & P6: Unresolved cross-release linkage, no external freeze log, missing OD/OS/FoBMO, 1D Indiana limit, 997-eye reuse, no GCIPL/10-2."],
        ["27a", "Usability: Poor/missing inputs in care", "Not established: Retrospective research QC and valid-pixel masks handled degraded/corner-missing scans in study evaluation (Methods 2.1-2.2), with no live clinical input-handling protocol established."],
        ["27b", "Usability: User expertise & interaction", "Not established: Research scripts execute without manual grading, with no clinical user interface, workflow, or operator training specification established (Discussion P5-P6)."],
        ["27c", "Usability: Next research steps", "Conclusions & Discussion P6: Requires prospective multi-center cohorts pairing FoBMO-aligned macular GCIPL + peripapillary OCT with 10-2 perimetry and explicit OD/OS metadata before considering clinical use."],
    ]
    body.append(_three_line_table(ts4_h, ts4_r, [850, 2250, 6260]))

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
        "We are pleased to submit our original investigation for publication in *Translational Vision Science & Technology (TVST)*. Our manuscript examines a central evaluation challenge at the interface of quantitative optical coherence tomography (OCT), artificial intelligence, and glaucoma visual field (VF) testing.",
        "",
        "Across **1,888 quality-controlled eyes** from three public multi-center cohorts (Harvard-GDP and Harvard-GF screened for exact serialized 52-point TD and demographic-gated near-matches, permanently withholding the 300-subject Harvard-GF validation split due to 22 published exact TD/MD matches with GDP while noting absent cross-release participant IDs, plus external Indiana University NFL Perimetry evaluated on Spectralis circle scans), our study delivers three concrete methodological and empirical findings:",
        "",
        "1. **Exposing the Whole-Field False-Positive Redistribution Trap**: In retrospective held-out Stage 3 evaluation (`n = 997` eyes, `1,166` positive central regions across `492` eyes), regional percentile calibration appeared to surge central detection (`29.16%` vs `0.60%` for uncalibrated direct logistic; `11.66%` for ridge) under a descriptive `0.50` whole-field false-positive (FP)/eye budget strictly by shifting central FP burden upward (`+0.296`/eye same-model; `+0.220`/eye vs ridge) and reducing peripheral recall (`-28.23` and `-21.28` pp). When central FP burden was fixed at `0.10` central FP/eye, calibrated direct logistic (`9.78%`) trailed both uncalibrated direct logistic (`14.41%`, `-4.63 pp`) and pointwise ridge (`13.12%`).",
        "2. **Circumpapillary Bundle & Angular Density Limits Across Devices**: Population Jansonius mapping (`34.69%` vs `34.50%` on `n = 440` eyes in Stage 2) and ring densification (`8` to `40` exploratory features on Harvard; `8` vs `16` sectors extracted blind to VF outcomes in `n = 40` Indiana Spectralis eyes, `0.00 pp` point difference with wide `95% CI -7.14 to +29.41`) did not improve central sensitivity.",
        "3. **Exploratory Wide-Field 2D CNNs and Honest Within-Eye Boundaries**: Expanding coverage to `2x32x32` RNFL maps (`FullMapRNFLNet`, seeds `20261129`, `20261130`, `20261201`) raised empirical `0.10` cFP/eye detection to **`17.07%`** (`+3.95 pp` vs ridge; mean central AUC `0.706` vs `0.627`; transferred dev cutoff `15.44%` at `0.080` central FP/eye), balanced quadrant alerts (`97.6%` -> `44.5%` seed 0 / `47.7%` ensemble), and for seed-0 CNN improved mild-glaucoma AUC (`0.616` vs `0.538`). Equally importantly, we report negative and uncertain within-eye comparisons honestly: seed-0 CNN differed non-significantly from uncalibrated 8-sector direct logistic (`+1.97 pp`, `95% CI -1.07 to +5.98`) and showed uncertain differences in within-eye central 4-quadrant ranking concordance (`62.17%` vs `61.05%` pointwise ridge [`+1.12 pp`, CI `-3.02 to +5.40`], `62.64%` direct, and `63.55%` global summaries), underscoring the limits of peripapillary/wide-field RNFL alone.",
        "",
        f"This revised manuscript conforms strictly to *TVST* formatting specifications (136-character title, <250-word structured abstract with Translational Relevance, double-spaced line-numbered manuscript, RGB 300-DPI TIFF figures, verified AMA citations `1-30`, and subitem-level BMJ 2024 TRIPOD+AI reporting). Reproducible code and audit manifests are publicly archived at {REPO_URL}. All authors report no competing commercial relationships under ARVO policy and confirm this work is not under consideration elsewhere.",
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
        "3. `TVST_Supplementary_Material.docx` (Supplementary Tables S1-S3 + Official 52-row subitem-level BMJ 2024 TRIPOD+AI Table S4)",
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
