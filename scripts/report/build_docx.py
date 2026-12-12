#!/usr/bin/env python3
"""Build docs/report/report.docx from docs/report/report.md with pandoc (>= 3).

    PANDOC=/path/to/pandoc python3 scripts/report/build_docx.py

Title page, table of contents, Calibri body / Cambria headings, figures from docs/report/figures/.
The Markdown file stays the source; edit it, then rebuild. Title-page fields in TITLE below.
"""
import os
import re
import shutil
import subprocess
import tempfile
import zipfile

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SRC = os.path.join(REPO, "docs", "report", "report.md")
OUT = os.path.join(REPO, "docs", "report", "report.docx")
PANDOC = os.environ.get("PANDOC") or shutil.which("pandoc") or "pandoc"

TITLE = {
    "title": "A Bit-Exact FPGA Classifier for Cross-Subject EEG Pain Intensity",
    "subtitle": "Toward a real-time EEG pain-monitoring device on a Zynq-7010",
    "author": "G Sai Vamshi (B23263) · MSS Harshitha (B23272)",
    "date": "Faculty mentor: Dr. Shubajit Roy Chowdhury · School of Computing and Electrical Engineering (SCEE), IIT Mandi · Major Technical Project report, December 2026",
}


def body():
    s = open(SRC, encoding="utf-8").read()
    s = re.sub(r"\A# .*?\n", "", s)                       # title goes to metadata
    s = re.sub(r"\A\s*\*Final report.*?\*\s*\n---\s*\n", "", s, flags=re.S)  # repo-only preamble
    # pandoc needs a blank line before a list that follows a paragraph line
    lines, out = s.split("\n"), []
    item = re.compile(r"^(\s*)([-*]|\d+\.) ")
    for ln in lines:
        if item.match(ln) and out and out[-1].strip() and not item.match(out[-1]) \
                and not out[-1].startswith((" ", "|")) and not ln.startswith(" "):
            out.append("")
        out.append(ln)
    s = "\n".join(out)
    s = s.replace("\u25b6", ">").replace("\u25c0", "<")   # arrows missing from most mono fonts
    brk = '\n```{=openxml}\n<w:p><w:r><w:br w:type="page"/></w:r></w:p>\n```\n\n'
    s = brk + s.replace("## 1. Introduction", brk + "## 1. Introduction", 1)
    meta = "---\n" + "".join(f'{k}: "{v}"\n' for k, v in TITLE.items()) + "toc-title: Contents\n---\n\n"
    return meta + s


def reference_docx(tmp):
    ref = os.path.join(tmp, "ref.docx")
    with open(ref, "wb") as fh:
        fh.write(subprocess.check_output([PANDOC, "--print-default-data-file", "reference.docx"]))
    z = zipfile.ZipFile(ref)
    parts = {n: z.read(n) for n in z.namelist()}
    z.close()
    st = parts["word/styles.xml"].decode("utf-8")
    st = re.sub(r'w:ascii="[^"]*"', 'w:ascii="Calibri"', st)
    st = re.sub(r'w:hAnsi="[^"]*"', 'w:hAnsi="Calibri"', st)
    st = st.replace("w:asciiTheme=\"majorHAnsi\"", "w:ascii=\"Cambria\"").replace(
        "w:hAnsiTheme=\"majorHAnsi\"", "w:hAnsi=\"Cambria\"")
    for sid in ("VerbatimChar", "SourceCode"):      # keep code in a monospace font
        st = re.sub(r'(<w:style [^>]*w:styleId="%s".*?</w:style>)' % sid,
                    lambda m: m.group(1).replace('"Calibri"', '"Courier New"'), st, flags=re.S)
    parts["word/styles.xml"] = st.encode("utf-8")
    with zipfile.ZipFile(ref, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in parts.items():
            z.writestr(n, b)
    return ref


LOGO = os.path.join(REPO, "docs", "report", "figures", "iitmandi_logo.png")


def add_logo(parts, width_in=1.6):
    """Put the IIT Mandi logo, centred, above the title (pandoc's title block has no image slot)."""
    if not os.path.exists(LOGO) or "word/media/iitmandi_logo.png" in parts:
        return parts
    import struct
    png = open(LOGO, "rb").read()
    w, h = struct.unpack(">II", png[16:24])
    cx = int(width_in * 914400); cy = int(cx * h / w)
    parts["word/media/iitmandi_logo.png"] = png
    rels = parts["word/_rels/document.xml.rels"].decode("utf-8")
    rels = rels.replace("</Relationships>", '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Id="rIdLogo" Target="media/iitmandi_logo.png" /></Relationships>')
    parts["word/_rels/document.xml.rels"] = rels.encode("utf-8")
    ct = parts["[Content_Types].xml"].decode("utf-8")
    if 'Extension="png"' not in ct:
        ct = ct.replace("</Types>", '<Override PartName="/word/media/iitmandi_logo.png" ContentType="image/png" /></Types>')
    parts["[Content_Types].xml"] = ct.encode("utf-8")
    pic = ('<w:p><w:pPr><w:jc w:val="center" /><w:spacing w:after="240" /></w:pPr><w:r><w:drawing><wp:inline>'
           f'<wp:extent cx="{cx}" cy="{cy}" /><wp:docPr id="9001" name="IIT Mandi logo" descr="IIT Mandi logo" />'
           '<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/picture"><pic:pic>'
           '<pic:nvPicPr><pic:cNvPr id="9002" name="iitmandi_logo.png" /><pic:cNvPicPr /></pic:nvPicPr>'
           '<pic:blipFill><a:blip r:embed="rIdLogo" /><a:stretch><a:fillRect /></a:stretch></pic:blipFill>'
           f'<pic:spPr><a:xfrm><a:off x="0" y="0" /><a:ext cx="{cx}" cy="{cy}" /></a:xfrm><a:prstGeom prst="rect"><a:avLst /></a:prstGeom></pic:spPr>'
           '</pic:pic></a:graphicData></a:graphic></wp:inline></w:drawing></w:r></w:p>')
    doc = parts["word/document.xml"].decode("utf-8")
    m = re.search(r'<w:p>\s*<w:pPr>\s*<w:pStyle w:val="Title" />', doc)
    doc = doc[:m.start()] + pic + doc[m.start():]
    parts["word/document.xml"] = doc.encode("utf-8")
    return parts


def main():
    with tempfile.TemporaryDirectory() as tmp:
        md = os.path.join(tmp, "report.md")
        open(md, "w", encoding="utf-8").write(body())
        subprocess.check_call([PANDOC, md, "-o", OUT, "--from", "markdown+pipe_tables",
                               "--toc", "--toc-depth=2", "--shift-heading-level-by=-1",
                               "--resource-path", os.path.join(REPO, "docs", "report"),
                               "--reference-doc", reference_docx(tmp)])
    # ask Word to fill the table of contents when the file is opened
    z = zipfile.ZipFile(OUT)
    parts = {n: z.read(n) for n in z.namelist()}
    z.close()
    st = parts["word/settings.xml"].decode("utf-8")
    if "updateFields" not in st:
        st = re.sub(r"(<w:settings[^>]*>)", r'\1<w:updateFields w:val="true"/>', st, count=1)
    parts["word/settings.xml"] = st.encode("utf-8")
    parts = add_logo(parts)
    with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
        for n, b in parts.items():
            z.writestr(n, b)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
