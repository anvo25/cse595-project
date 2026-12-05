"""Fill slides 5 (PAI) and 6 (OPERA) of the draft deck in the style of slide 4 (VCD)."""
import copy, sys
from xml.sax.saxutils import escape
from lxml import etree
from pptx import Presentation
from pptx.opc.constants import RELATIONSHIP_TYPE as RT
from PIL import ImageFont

SRC, OUT = sys.argv[1], sys.argv[2]
import os
FONTS = os.path.expanduser('~/.local/share/fonts')  # Carlito-*.ttf (same widths as Calibri)
NS = ('xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
      'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main" '
      'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"')
E = lambda inch: int(round(inch * 914400))
WARN = []


# ---------- text fit check with Carlito (same widths as Calibri) ----------
_font_cache = {}
def font(pt, bold):
    k = (pt, bold)
    if k not in _font_cache:
        _font_cache[k] = ImageFont.truetype(f"{FONTS}/Carlito-{'Bold' if bold else 'Regular'}.ttf", int(pt * 10))
    return _font_cache[k]

def lines_needed(text, pt, bold, width_in):
    f = font(pt, bold)
    width_px = width_in * 72 * 10  # font loaded at 10x pt; 1 pt = 1/72 in
    n, cur = 0, ''
    for para in text.split('\n'):
        cur, n = '', n + 1
        for w in para.split(' '):
            trial = (cur + ' ' + w).strip()
            if f.getlength(trial) <= width_px:
                cur = trial
            else:
                if cur:
                    n += 1
                cur = w
                if f.getlength(w) > width_px:
                    WARN.append(f'word too wide: {w!r} at {pt}pt in {width_in:.2f}in')
    return n

def check(name, paras, w, h):
    """paras: list of (text, pt, bold, space_after_pt, line_spacing). Warn if they need more height than h."""
    total = 0
    for text, pt, bold, aft, ls in paras:
        total += lines_needed(text, pt, bold, w) * pt * 1.2 * ls / 72 + aft / 72
    if total > h + 0.01:
        WARN.append(f'{name}: needs {total:.2f}in, box {h:.2f}in')
    return total


# ---------- XML builders ----------
class Slide:
    def __init__(self, slide, pic_part):
        self.s = slide
        self.tree = slide.shapes._spTree
        self.nid = 1000
        self.pic_rid = slide.part.relate_to(pic_part, RT.IMAGE)

    def _add(self, xml):
        el = etree.fromstring(f'<root {NS}>{xml}</root>')[0]
        self.tree.append(el)

    def _id(self, name):
        self.nid += 1
        return f'<p:cNvPr id="{self.nid}" name="{escape(name)}"/>'

    @staticmethod
    def clr(c, alpha=None):
        a = f'<a:alpha val="{int(alpha * 1000)}"/>' if alpha is not None else ''
        return f'<a:schemeClr val="{c}">{a}</a:schemeClr>'

    def shape(self, name, x, y, w, h, geom='rect', fill=None, fill_alpha=None, line=None, lw=1.0, dash=None, adj=None):
        av = f'<a:gd name="adj" fmla="val {adj}"/>' if adj is not None else ''
        f = f'<a:solidFill>{self.clr(fill, fill_alpha)}</a:solidFill>' if fill else '<a:noFill/>'
        d = f'<a:prstDash val="{dash}"/>' if dash else ''
        ln = (f'<a:ln w="{int(lw * 12700)}"><a:solidFill>{self.clr(line)}</a:solidFill>{d}</a:ln>' if line else '<a:ln><a:noFill/></a:ln>')
        self._add(f'<p:sp><p:nvSpPr>{self._id(name)}<p:cNvSpPr/><p:nvPr/></p:nvSpPr><p:spPr>'
                  f'<a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
                  f'<a:prstGeom prst="{geom}"><a:avLst>{av}</a:avLst></a:prstGeom>{f}{ln}</p:spPr>'
                  f'<p:txBody><a:bodyPr/><a:lstStyle/><a:p><a:endParaRPr lang="en-US"/></a:p></p:txBody></p:sp>')

    @staticmethod
    def run(text, pt, color, bold=False, italic=False):
        return (f'<a:r><a:rPr lang="en-US" sz="{int(pt * 100)}" b="{1 if bold else 0}" i="{1 if italic else 0}" dirty="0">'
                f'<a:solidFill>{Slide.clr(color)}</a:solidFill>'
                f'<a:latin typeface="Calibri"/><a:ea typeface="Calibri"/><a:cs typeface="Calibri"/><a:sym typeface="Calibri"/>'
                f'</a:rPr><a:t>{escape(text)}</a:t></a:r>')

    def text(self, name, x, y, w, h, paras, anchor='t', align='l', fit=True):
        """paras: list of dicts {runs:[(text,pt,color,bold)], bullet:bool, aft:pt, align, ls}"""
        ps, chk = [], []
        for p in paras:
            al = p.get('align', align)
            ls = p.get('ls', 1.0)
            aft = p.get('aft', 0)
            bef = p.get('bef', 0)
            if p.get('bullet'):
                ppr = (f'<a:pPr marL="228600" indent="-228600" algn="{al}"><a:lnSpc><a:spcPct val="{int(ls * 100000)}"/></a:lnSpc>'
                       f'<a:spcBef><a:spcPts val="{int(bef * 100)}"/></a:spcBef><a:spcAft><a:spcPts val="{int(aft * 100)}"/></a:spcAft>'
                       f'<a:buClr>{self.clr(p.get("buclr", "accent1"))}</a:buClr><a:buSzPct val="100000"/><a:buFont typeface="Arial"/><a:buChar char="•"/></a:pPr>')
            else:
                ppr = (f'<a:pPr marL="0" indent="0" algn="{al}"><a:lnSpc><a:spcPct val="{int(ls * 100000)}"/></a:lnSpc>'
                       f'<a:spcBef><a:spcPts val="{int(bef * 100)}"/></a:spcBef><a:spcAft><a:spcPts val="{int(aft * 100)}"/></a:spcAft><a:buNone/></a:pPr>')
            runs = ''.join(self.run(t, pt, c, b) for t, pt, c, b in p['runs'])
            ps.append(f'<a:p>{ppr}{runs}</a:p>')
            txt = ''.join(t for t, *_ in p['runs'])
            pt = max(r[1] for r in p['runs'])
            bold = all(r[3] for r in p['runs'])
            chk.append((txt, pt, bold, aft + bef, ls))
        if fit:
            check(name, chk, w - (0.25 if any(p.get('bullet') for p in paras) else 0), h)
        self._add(f'<p:sp><p:nvSpPr>{self._id(name)}<p:cNvSpPr txBox="1"/><p:nvPr/></p:nvSpPr><p:spPr>'
                  f'<a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
                  f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:noFill/><a:ln><a:noFill/></a:ln></p:spPr>'
                  f'<p:txBody><a:bodyPr wrap="square" lIns="0" tIns="0" rIns="0" bIns="0" anchor="{anchor}"><a:noAutofit/></a:bodyPr>'
                  f'<a:lstStyle/>{"".join(ps)}</p:txBody></p:sp>')

    def label(self, name, x, y, w, h, text, pt, color, bold=False, align='l', anchor='t'):
        self.text(name, x, y, w, h, [{'runs': [(t, pt, color, bold)]} for t in text.split('\n')], anchor=anchor, align=align)

    def arrow(self, name, x1, y1, x2, y2, color='lt2', lw=1.25, head=True, dash=None):
        fx = ' flipH="1"' if x2 < x1 else ''
        fy = ' flipV="1"' if y2 < y1 else ''
        d = f'<a:prstDash val="{dash}"/>' if dash else ''
        tail = '<a:tailEnd type="triangle" w="med" len="med"/>' if head else ''
        self._add(f'<p:cxnSp><p:nvCxnSpPr>{self._id(name)}<p:cNvCxnSpPr/><p:nvPr/></p:nvCxnSpPr><p:spPr>'
                  f'<a:xfrm{fx}{fy}><a:off x="{E(min(x1, x2))}" y="{E(min(y1, y2))}"/><a:ext cx="{E(abs(x2 - x1))}" cy="{E(abs(y2 - y1))}"/></a:xfrm>'
                  f'<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom><a:noFill/>'
                  f'<a:ln w="{int(lw * 12700)}"><a:solidFill>{self.clr(color)}</a:solidFill>{d}{tail}</a:ln></p:spPr></p:cxnSp>')

    def picture(self, name, x, y, w, h, descr):
        self._add(f'<p:pic><p:nvPicPr><p:cNvPr id="{self._next()}" name="{escape(name)}" descr="{escape(descr)}"/>'
                  f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                  f'<p:blipFill><a:blip r:embed="{self.pic_rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                  f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
                  f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln w="9525"><a:solidFill>{self.clr("accent4")}</a:solidFill></a:ln></p:spPr></p:pic>')

    def image(self, name, path, x, y, w, h, descr):
        _, rid = self.s.part.get_or_add_image_part(path)
        self._add(f'<p:pic><p:nvPicPr><p:cNvPr id="{self._next()}" name="{escape(name)}" descr="{escape(descr)}"/>'
                  f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
                  f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
                  f'<p:spPr><a:xfrm><a:off x="{E(x)}" y="{E(y)}"/><a:ext cx="{E(w)}" cy="{E(h)}"/></a:xfrm>'
                  f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom><a:ln w="9525"><a:solidFill>{self.clr("accent4")}</a:solidFill></a:ln></p:spPr></p:pic>')

    def _next(self):
        self.nid += 1
        return self.nid

    # ---- deck-specific pieces (copied from the VCD slide's look) ----
    def panel(self, x, y, w, h, letter, title):
        self.shape(f'Panel {letter}', x, y, w, h, 'roundRect', fill='dk2', line='accent4', lw=1, adj=2909)
        self.shape(f'Badge {letter}', x + 0.25, y + 0.22, 0.36, 0.36, 'ellipse', fill='accent6', line='accent1', lw=1)
        self.label(f'Badge {letter} text', x + 0.25, y + 0.22, 0.36, 0.36, letter, 13, 'accent1', True, 'ctr', 'ctr')
        self.label(f'Panel {letter} title', x + 0.75, y + 0.2, w - 1.0, 0.4, title, 16, 'lt1', True, 'l', 'ctr')

    def pill(self, name, x, y, w, h, text, active=True):
        self.shape(name, x, y, w, h, 'roundRect', fill='accent5', line='accent1' if active else 'accent4', lw=1, adj=50000)
        self.label(name + ' text', x, y, w, h, text, 12, 'lt1', True, 'ctr', 'ctr')

    def bar(self, name, x, y, frac, color, track=1.0):
        self.shape(name + ' track', x, y, track, 0.2, 'rect', fill='accent5')
        if frac > 0:
            self.shape(name + ' fill', x, y, track * frac, 0.2, 'rect', fill=color)

    def bullets(self, x, y, w, h, groups):
        paras = []
        for gi, (head, items) in enumerate(groups):
            paras.append({'runs': [(head, 14, 'accent1', True)], 'aft': 5, 'bef': 12 if gi else 0})
            if isinstance(items, str):  # one plain sentence, no bullet
                paras.append({'runs': [(items, 15, 'lt1', False)], 'aft': 4, 'ls': 1.0})
                continue
            for it in items:
                paras.append({'runs': [(it, 15, 'lt1', False)], 'bullet': True, 'aft': 7, 'ls': 1.0})
        self.text('Plain-words bullets', x, y, w, h, paras)

    def pipeline(self, highlights, callouts):
        """Panel c: Image -> Vision encoder -> Language model -> Next-word scores -> Pick the word."""
        names = ['Image', 'Vision encoder', 'Language model', 'Next-token logits', 'Decoding']
        x0, y, w, h, gap = 5.23, 5.42, 1.15, 0.56, 0.38
        xs = [x0 + i * (w + gap) for i in range(5)]
        self.label('Words in', xs[2] - 0.55, 4.96, w + 1.1, 0.24, '+ prompt and generated tokens', 10, 'lt2', False, 'ctr', 'b')
        self.arrow('Words in arrow', xs[2] + w / 2, 5.22, xs[2] + w / 2, y - 0.02)
        for i, (nx, nm) in enumerate(zip(xs, names)):
            on = i in highlights
            self.shape(f'Stage {nm}', nx, y, w, h, 'roundRect', fill='accent6' if on else 'accent5',
                       line='accent1' if on else 'accent4', lw=1.75 if on else 1, adj=16667)
            self.label(f'Stage {nm} text', nx + 0.05, y, w - 0.1, h, nm, 12, 'lt1' if on else 'lt2', on, 'ctr', 'ctr')
            if i < 4:
                self.arrow(f'Stage arrow {i}', nx + w + 0.04, y + h / 2, xs[i + 1] - 0.04, y + h / 2)
        for i, txt in callouts.items():
            self.label(f'Callout {i}', xs[i] - 0.25, y + h + 0.08, w + 0.5, 0.5, txt, 12, 'accent1', True, 'ctr', 't')
        self.label('Weights note', 5.23, 6.52, 7.0, 0.24, 'Training-free: the model weights never change.', 11, 'lt2')


def credit(sl):
    sl.label('Photo credit', 6.9, 7.02, 5.2, 0.3, 'Puppy photo: “Beagle puppy sitting on grass”, Wikimedia Commons, CC BY-SA 3.0',
             9, 'lt2', False, 'r', 'ctr')


prs = Presentation(SRC)
vcd, pai_s, opera_s = prs.slides[3], prs.slides[4], prs.slides[5]
# the puppy image used on the VCD slide (336x336, "Real image")
pic = [sh for sh in vcd.shapes if sh.name == 'Google Shape;208;p5'][0]
pic_part = vcd.part.related_part(pic._element.blipFill.blip.rEmbed)

# ======================= PAI =======================
s = Slide(pai_s, pic_part)
s.panel(0.6, 1.4, 4.15, 5.46, 'a', 'What is PAI?')
s.bullets(0.85, 2.05, 3.7, 4.65, [
    ('Main idea', 'LLaVA hallucinates when it relies on the language prior, so PAI boosts image attention and removes the prior.'),
    ('How it works', [
        'PAI boosts attention to image tokens.',
        'It reruns the prompt with no image.',
        'Those logits are the language prior.',
        'PAI subtracts the prior logits.',
    ]),
    ('Our extension', [
        'The official code skips the first token.',
        'We boost the first token too.',
        'On POPE, it is the Yes/No answer.',
    ]),
])

s.panel(4.98, 1.4, 7.75, 2.75, 'b', 'Example: scoring the next token')
s.text('Prompt line', 5.28, 2.0, 7.2, 0.24, [{'runs': [
    ('Prompt: ', 11, 'lt2', False), ('“Describe this image.”', 11, 'lt1', False),
    ('      Answer so far: ', 11, 'lt2', False), ('“A puppy sits on the grass. There is also a ___”', 11, 'lt1', False)]}])
# row 1: image + prompt, attention to the image turned up
s.picture('Example image', 5.28, 2.36, 0.62, 0.62, 'Beagle puppy sitting on grass')
s.label('Row 1 label', 6.05, 2.3, 1.75, 0.24, 'Image + prompt', 11, 'accent1', True)
s.arrow('Row 1 in', 5.97, 2.77, 6.48, 2.77)
s.pill('LLaVA 1', 6.53, 2.57, 0.9, 0.4, 'LLaVA')
s.label('Row 1 note', 6.08, 2.99, 1.8, 0.2, 'image attention boosted', 9, 'accent1', True, 'ctr')
s.arrow('Row 1 out', 7.48, 2.77, 7.76, 2.77)
s.label('R1 collar', 7.83, 2.47, 0.55, 0.28, 'collar', 11, 'lt2')
s.bar('R1 collar bar', 8.38, 2.51, 0.8, 'accent1')
s.label('R1 ball', 7.83, 2.81, 0.55, 0.28, 'ball', 11, 'lt2')
s.bar('R1 ball bar', 8.38, 2.85, 0.45, 'accent1')
# row 2: same prompt, no image
s.shape('No image box', 5.28, 3.3, 0.62, 0.62, 'rect', line='accent4', lw=1, dash='dash')
s.label('No image box text', 5.28, 3.3, 0.62, 0.62, 'no image', 9, 'lt2', False, 'ctr', 'ctr')
s.label('Row 2 label', 6.05, 3.24, 1.75, 0.24, 'Prompt only', 11, 'lt2', True)
s.arrow('Row 2 in', 5.97, 3.7, 6.48, 3.7)
s.pill('LLaVA 2', 6.53, 3.5, 0.9, 0.4, 'LLaVA')
s.arrow('Row 2 out', 7.48, 3.7, 7.76, 3.7)
s.label('R2 collar', 7.83, 3.4, 0.55, 0.28, 'collar', 11, 'lt2')
s.bar('R2 collar bar', 8.38, 3.44, 0.25, 'lt2')
s.label('R2 ball', 7.83, 3.74, 0.55, 0.28, 'ball', 11, 'lt2')
s.bar('R2 ball bar', 8.38, 3.78, 0.7, 'lt2')
s.label('Scores caption', 7.83, 3.99, 1.6, 0.16, 'next-token logits', 9, 'lt2')
# subtract
s.arrow('To subtract 1', 9.43, 2.8, 9.53, 2.95)
s.arrow('To subtract 2', 9.43, 3.7, 9.53, 3.5)
s.shape('Subtract box', 9.58, 2.62, 1.55, 1.2, 'roundRect', fill='accent6', line='accent1', lw=1, adj=6667)
s.text('Subtract text', 9.65, 2.67, 1.41, 1.1, [
    {'runs': [('Subtract', 13, 'accent1', True)], 'align': 'ctr', 'aft': 3},
    {'runs': [('image + prompt', 11, 'lt1', False)], 'align': 'ctr'},
    {'runs': [('− prompt only', 11, 'lt1', False)], 'align': 'ctr', 'aft': 3},
    {'runs': [('prior removed', 11, 'lt2', False)], 'align': 'ctr'},
], anchor='ctr')
s.arrow('To final', 11.18, 3.22, 11.38, 3.22)
s.label('Final label', 11.43, 2.57, 1.2, 0.28, 'Final logits', 11, 'lt2')
s.label('F collar', 11.43, 2.89, 0.5, 0.28, 'collar', 11, 'lt2')
s.bar('F collar bar', 11.95, 2.93, 0.95, 'accent3', track=0.6)
s.label('F ball', 11.43, 3.23, 0.5, 0.28, 'ball', 11, 'lt2')
s.bar('F ball bar', 11.95, 3.27, 0.08, 'accent2', track=0.6)
s.label('Winner', 11.43, 3.57, 1.3, 0.28, '“collar” wins', 11, 'accent3', True)

s.panel(4.98, 4.38, 7.75, 2.48, 'c', 'Where PAI acts')
s.pipeline({2, 3}, {2: '① Scale up image\nattention.', 3: '② Subtract text-only\nlogits.'})
credit(s)
pai_s.notes_slide.notes_text_frame.text = (
    "PAI stands for Paying More Attention to Image. LLaVA hallucinates when it relies on its language prior instead of the image. "
    "PAI fixes this at decoding time in two steps. First, it scales up the attention to the image tokens in the language model. "
    "Second, it runs the same prompt without the image. Those text-only logits are the language prior, and PAI subtracts them from the image logits. "
    "In the example, the answer so far ends with There is also a. With the image, collar has the highest logit, because the puppy wears a yellow collar. "
    "With the prompt only, ball has the highest logit, which comes from the prior. After the subtraction, collar wins. "
    "Our extension: the official code skips the attention boost at the first generated token. On POPE that token is the Yes or No answer, so we boost it too.")

# ======================= OPERA =======================
s = Slide(opera_s, pic_part)
s.panel(0.6, 1.4, 4.15, 5.46, 'a', 'What is OPERA?')
s.bullets(0.85, 2.05, 3.7, 4.65, [
    ('Main idea', 'Hallucinations follow attention piling onto summary tokens, so OPERA penalizes this in beam search.'),
    ('How it works', [
        'New tokens attend to a summary token.',
        'OPERA keeps several beam candidates.',
        'This pattern gets a penalty.',
        'If it repeats, OPERA rolls back.',
    ]),
    ('Our extension', [
        'We normalize the image-attention reward across candidates.',
        'We decay its weight gradually.',
    ]),
])

s.panel(4.98, 1.4, 7.75, 2.75, 'b', 'Example: the attention pattern')
s.picture('Example image', 5.28, 2.15, 0.8, 0.8, 'Beagle puppy sitting on grass')
s.label('Caption so far label', 5.28, 3.03, 1.8, 0.22, 'Caption so far', 10, 'lt2')
s.text('Caption so far', 5.28, 3.25, 1.8, 0.8, [
    {'runs': [('“A puppy sits on the grass. There is also a ___”', 11, 'lt1', False)]}])
# attention grid
s.label('Grid title', 7.25, 2.08, 2.5, 0.24, 'Attention of each new token', 11, 'lt2')
cols = ['image', 'puppy', 'grass', '“.”', 'new']
rows = ['There', 'is', 'also', 'a']
gx, gy, cw, ch = 7.75, 2.58, 0.4, 0.27
vals = [  # attention share, made up to show the pattern
    [0.45, 0.15, 0.15, 0.80, 0.10],
    [0.30, 0.10, 0.10, 0.85, 0.20],
    [0.20, 0.10, 0.10, 0.90, 0.20],
    [0.12, 0.08, 0.08, 0.92, 0.25],
]
for j, c in enumerate(cols):
    s.label(f'Col {c}', gx + j * cw - 0.05, gy - 0.25, cw + 0.1, 0.22, c, 10,
            'accent2' if c == '“.”' else 'lt2', c == '“.”', 'ctr', 'b')
for i, r in enumerate(rows):
    s.label(f'Row {r}', gx - 0.55, gy + i * ch, 0.5, ch, r, 10, 'lt2', False, 'r', 'ctr')
    for j in range(len(cols)):
        v = vals[i][j]
        s.shape(f'Cell {i}{j}', gx + j * cw, gy + i * ch, cw, ch, 'rect',
                fill='accent2' if j == 3 else 'accent1', fill_alpha=round(v * 100), line='accent4', lw=0.5)
s.shape('Stare outline', gx + 3 * cw - 0.02, gy - 0.02, cw + 0.04, 4 * ch + 0.04, 'rect', line='accent2', lw=2)
s.label('Grid note', 7.2, 3.74, 2.6, 0.24, 'Attention piles onto “.”', 11, 'accent2', True, 'ctr')
s.arrow('To candidates', 9.85, 3.0, 10.05, 3.0)
# candidates
s.shape('Cand bad', 10.1, 2.12, 2.43, 0.74, 'roundRect', fill='accent5', line='accent2', lw=1.25, adj=12000)
s.text('Cand bad text', 10.22, 2.16, 2.2, 0.66, [
    {'runs': [('“…also a ball.”', 12, 'lt1', False)], 'aft': 2},
    {'runs': [('✕ attends to “.” → penalty', 11, 'accent2', True)]}], anchor='ctr')
s.shape('Cand good', 10.1, 2.96, 2.43, 0.74, 'roundRect', fill='accent5', line='accent3', lw=1.25, adj=12000)
s.text('Cand good text', 10.22, 3.0, 2.2, 0.66, [
    {'runs': [('“…a yellow collar.”', 12, 'lt1', False)], 'aft': 2},
    {'runs': [('✓ attends to image → kept', 11, 'accent3', True)]}], anchor='ctr')
s.label('Rollback note', 10.1, 3.76, 2.43, 0.3, 'If the pattern repeats, OPERA rolls back.', 10, 'lt2', False, 'ctr')

s.panel(4.98, 4.38, 7.75, 2.48, 'c', 'Where OPERA acts')
s.pipeline({2, 4}, {2: '① Read the\nattention map.', 4: '② Penalize the beam\nor roll back.'})
credit(s)
opera_s.notes_slide.notes_text_frame.text = (
    "OPERA is based on an attention pattern. Right before a hallucination, new tokens attend mostly to a few summary tokens, "
    "such as the period at the end of a sentence, and less to the image. OPERA keeps several candidates with beam search "
    "and gives a penalty to the candidates that show this pattern. If the pattern keeps repeating, OPERA rolls back to the summary token "
    "and picks a different next token. Our extension: we normalize the image-attention reward across candidates, "
    "and decay its weight gradually over the answer instead of switching it off at a fixed point.")

# ======================= RESULTS: QUANTITATIVE (slide 7) =======================
res_q = prs.slides[6]
res_q.shapes.title.text_frame.paragraphs[0].runs[0].text = 'Results: quantitative'
s = Slide(res_q, pic_part)
s.panel(0.6, 1.4, 7.55, 5.46, 'a', 'CHAIR and POPE on our shared subset')
TABLE = [  # CHAIRs, CHAIRi, recall, POPE F1 random, popular, adversarial (root README.md)
    ('VCD (Moses)', [('LLaVA baseline', [54.0, 14.7, 79.2, 87.1, 86.9, 81.1]),
                     ('VCD original (noise)', [52.0, 14.0, 83.2, 85.7, 85.2, 80.1]),
                     ('+ extension (blur)', [66.0, 18.9, 84.4, 85.2, 85.5, 80.7])]),
    ('PAI (An)', [('LLaVA baseline', [64.0, 17.1, 77.3, 86.3, 85.4, 80.5]),
                  ('PAI original', [54.0, 15.4, 81.8, 87.2, 85.9, 80.7]),
                  ('+ extension (first token)', [50.0, 14.2, 77.3, 87.3, 86.6, 81.1])]),
    ('OPERA (Om)', [('LLaVA baseline', [62.0, 17.6, 76.7, 86.9, 85.8, 80.9]),
                    ('OPERA original', [46.0, 12.6, 81.8, 88.0, 87.3, 82.1]),
                    ('+ extension (normalized)', [56.0, 13.4, 77.3, 86.4, 85.9, 81.1])]),
]
HEADS = ['CHAIRs ↓', 'CHAIRi ↓', 'Recall ↑', 'POPE F1\nrandom ↑', 'POPE F1\npopular ↑', 'POPE F1\nadvers. ↑']
LOWER = [True, True, False, False, False, False]
tx, lw_, cw_, ty, rh = 0.85, 1.95, 0.85, 2.05, 0.28
for j, h in enumerate(HEADS):
    s.label(f'Head {j}', tx + lw_ + j * cw_, ty, cw_, 0.42, h, 10, 'lt2', True, 'ctr', 'b')
s.shape('Head rule', tx, ty + 0.48, lw_ + 6 * cw_, 0.0, 'rect', line='accent4', lw=1)
y = ty + 0.55
for team, rows in TABLE:
    s.label(f'Team {team}', tx, y, lw_ + 6 * cw_, rh, team, 12, 'accent1', True, 'l', 'ctr')
    y += rh
    base = rows[0][1]
    for name, vals in rows:
        is_base = name.startswith('LLaVA')
        s.label(f'Row {team} {name}', tx + 0.15, y, lw_ - 0.15, rh, name, 11, 'lt2' if is_base else 'lt1', False, 'l', 'ctr')
        for j, v in enumerate(vals):
            runs = [(f'{v:.1f}', 12, 'lt2' if is_base else 'lt1', False)]
            if not is_base:
                d = round(v - base[j], 1)
                good = (d < 0) if LOWER[j] else (d > 0)
                runs.append((f' {"+" if d > 0 else "−" if d < 0 else "±"}{abs(d):.1f}', 9,
                             'lt2' if d == 0 else ('accent3' if good else 'accent2'), True))
            s.text(f'Cell {team} {name} {j}', tx + lw_ + j * cw_, y, cw_, rh, [{'runs': runs, 'align': 'ctr'}], anchor='ctr', fit=False)
        y += rh
    y += 0.04
s.text('Table note', tx, 6.22, 7.05, 0.55, [{'runs': [(
    'LLaVA-1.5-7B, 5 beams. CHAIR: 50 COCO images. POPE: 500 questions per split. Small numbers show the change from each '
    'team’s own baseline (green = better, red = worse), since each method ran in its own codebase.', 10, 'lt2', False)]}])

s.panel(8.38, 1.4, 4.35, 5.46, 'b', 'Findings')
s.text('Findings', 8.63, 2.05, 3.9, 4.7, [
    {'runs': [(t, 14, 'lt1', False)], 'bullet': True, 'aft': 9} for t in [
        'OPERA reduces hallucination the most. CHAIRs falls from 62 to 46, and POPE F1 rises on all three splits.',
        'OPERA is also the slowest, at about 44 s per caption compared with 7 s for plain beam search.',
        'Our PAI extension beats the PAI original. CHAIRs drops 14 points instead of 10, and POPE F1 is higher on every split.',
        'VCD barely changes CHAIRs and lowers POPE F1, because the model answers “yes” more often.',
        'Only the PAI extension beats its original. The OPERA and VCD extensions do worse on captions.',
        'The gaps are small, since one image moves CHAIRs by 2 points on 50 images.',
    ]])
res_q.notes_slide.notes_text_frame.text = (
    "This table compares all three methods on the same subset. Each method is compared with its own LLaVA baseline, because each ran in its own codebase. "
    "Green means better than that baseline and red means worse. OPERA gives the largest drop in CHAIRs, from 62 to 46, and improves POPE F1 on every split, "
    "but it is about six times slower. Our PAI extension beats the PAI original on CHAIRs and on all POPE splits. VCD barely helps captions and lowers POPE F1, "
    "because the model says yes more often. Only one of our three extensions beats its original. With 50 images, one image moves CHAIRs by 2 points, so these gaps are small.")

# ======================= RESULTS: QUALITATIVE (new slide 8) =======================
lay = res_q.slide_layout
res_l = prs.slides.add_slide(lay)
for ph in list(res_l.placeholders):
    ph._element.getparent().remove(ph._element)
for sh in res_q.shapes:
    if sh.is_placeholder:
        res_l.shapes._spTree.append(copy.deepcopy(sh._element))
res_l.shapes.title.text_frame.paragraphs[0].runs[0].text = 'Results: qualitative'
ids = prs.slides._sldIdLst
el = ids[-1]; ids.remove(el); ids.insert(7, el)
s = Slide(res_l, pic_part)
R, G, M = 'accent2', 'accent3', 'lt2'
def example(x, letter, title, img, iw, ih, rows):
    s.panel(x, 1.4, 4.0, 5.46, letter, title)
    s.image(f'Example {letter} image', img, x + (4.0 - iw) / 2, 2.02, iw, ih, 'COCO validation image')
    paras = []
    for ok, label, parts in rows:
        runs = [('✓ ' if ok else '✗ ', 12, G if ok else R, True), (label + '  ', 12, 'accent1', True)]
        for i, part in enumerate(parts):
            runs.append((part, 12, R if i % 2 else 'lt1', bool(i % 2)))
        paras.append({'runs': runs, 'aft': 6})
    s.text(f'Example {letter} captions', x + 0.25, 4.3, 3.5, 2.45, paras)
example(0.6, 'a', 'Image 73: invented cars', 'assets/coco_73.jpg', 1.85, 2.1, [
    (False, 'LLaVA', ['“…there are ', 'two cars', ' visible in the scene.”']),
    (True, 'OPERA', ['“…two other motorcycles visible in the background…” (no cars)']),
    (False, 'OPERA + ext.', ['“…there are ', 'two cars', ' in the scene.”']),
    (False, 'PAI', ['“…there are ', 'two cars', ' in the scene. A ', 'person', ' is also present…”']),
    (False, 'PAI + ext.', ['“…', 'two cars', ' visible in the background… A ', 'person', ' can also be seen…”']),
])
example(4.78, 'b', 'Image 42: invented backpack', 'assets/coco_42.jpg', 2.81, 2.1, [
    (False, 'LLaVA', ['“…there is a ', 'backpack', ' located on the left side of the scene…”']),
    (False, 'PAI', ['“…there is a ', 'backpack', ' located on the left side of the scene.”']),
    (True, 'PAI + ext.', ['“…a brown dog is curled up and sleeping on a shelf filled with various shoes.” (no backpack)']),
])
s.label('Example b note', 5.03, 6.2, 3.5, 0.55, 'Baseline and PAI captions here come from PAI’s codebase. OPERA’s baseline did not invent the backpack on this image.', 10, 'lt2')
s.panel(8.96, 1.4, 3.77, 5.46, 'c', 'Findings')
s.text('Findings', 9.21, 2.05, 3.32, 4.7, [
    {'runs': [(t, 14, 'lt1', False)], 'bullet': True, 'aft': 9} for t in [
        'LLaVA invents objects that often appear with the scene, such as cars next to a parked motorcycle or a backpack next to shoes.',
        'OPERA removes the invented cars, but the OPERA extension and both PAI versions keep them.',
        'Our PAI extension removes the invented backpack, which the baseline and the PAI original both keep.',
        'Some errors are not COCO objects, so CHAIR misses them. OPERA and our PAI extension both describe a “sidecar” that is not there.',
    ]])
s.label('Image credit', 6.9, 7.02, 5.2, 0.3, 'Images: COCO 2014 validation set, ids 73 and 42', 9, 'lt2', False, 'r', 'ctr')
res_l.notes_slide.notes_text_frame.text = (
    "Here are two captions from the CHAIR subset. Red words are objects that are not in the image. On image 73, LLaVA says there are two cars, "
    "which often appear next to a parked motorcycle. OPERA removes the cars, but the OPERA extension and both PAI versions keep them. "
    "On image 42, LLaVA and the PAI original invent a backpack next to the shoes, and our PAI extension removes it. "
    "Some errors are not COCO objects, so CHAIR does not count them. For example, OPERA and our PAI extension describe a sidecar that is not there.")

prs.save(OUT)
print('saved', OUT)
print('\n'.join(WARN) if WARN else 'text fit: all boxes OK')
