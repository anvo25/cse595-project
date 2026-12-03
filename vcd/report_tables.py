from html import escape
import json
from pathlib import Path
from benchmarks import write_file
POPE = {"accuracy": "Acc", "precision": "Prec", "recall": "Rec", "f1": "F1", "fpr": "FPR", "yes_ratio": "Yes %"}
CHAIR = {"chair_s": "CHAIR_s", "chair_i": "CHAIR_i", "recall": "Recall", "words": "Words"}
DECODINGS = {"beam5": "5-beam", "sample": "Direct sampling"}
METHOD_NAMES = {"baseline": "", "vcd": " + VCD", "vcd_blur": " + VCD + blur"}
def cell(key, value, base, show_delta, hide):
    if value is None or hide:
        return "—", "", ""
    scale = 1 if key == "words" else 100
    number = f"{value * scale:.1f}"
    if not show_delta or base is None:
        return number, "", ""
    diff = round((value - base) * scale, 1) or 0.0
    tone = ""
    if diff and key not in ("yes_ratio", "words"):
        improved = diff < 0 if key in ("fpr", "chair_s", "chair_i") else diff > 0
        tone = "improved" if improved else "worse"
    return number, f" ({diff:+.1f})", tone
def write_report(result, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    sections = []
    text = []
    methods = result["methods"]
    paired = "baseline" in methods and len(methods) > 1
    for task, cols in [("pope", POPE), ("chair", CHAIR)]:
        groups = result.get(task, [])
        if not groups:
            continue
        header = ["Method", *cols.values()]
        html = ["<h2>" + task.upper() + "</h2><table><thead><tr>" +
                "".join(f'<th scope="col">{c}</th>' for c in header) + "</tr></thead><tbody>"]
        text.extend(["", task.upper()])
        table_rows = [header]
        for group in groups:
            label = DECODINGS[group["selection"]] + (" · " + group["group"] if task == "pope" else "")
            html.append(f'<tr class="group"><th colspan="{len(header)}">{escape(label)}</th></tr>')
            table_rows.append([label])
            for method in methods:
                name = result["model_label"] + METHOD_NAMES[method]
                if method != "baseline" and paired:
                    name += " (Δ)"
                row = [name]
                html.append(f'<tr class="{method}"><th scope="row">{escape(name)}</th>')
                for key in cols:
                    base = group["baseline"][key] if paired else None
                    number, delta, tone = cell(key, group[method][key], base, paired and method != "baseline",
                                               key == "yes_ratio" and group["group"] == "average")
                    row.append(number + delta)
                    html.append(f'<td>{number}<span class="{tone}">{delta}</span></td>')
                html.append("</tr>")
                table_rows.append(row)
        widths = [max(len(row[i]) for row in table_rows if len(row) == len(header)) for i in range(len(header))]
        for row in table_rows:
            if len(row) == 1:
                text.append(row[0])
            else:
                numbers = [value.rjust(width) for value, width in zip(row[1:], widths[1:])]
                text.append("  ".join([row[0].ljust(widths[0]), *numbers]))
        html.append("</tbody></table>")
        sections.extend(html)
    notes = ["Rates are percentages."]
    if paired:
        notes.append("Δ is each VCD variant minus the baseline, in percentage points or words.")
    if result.get("pope"):
        notes.append("POPE averages weight the three variants equally. Yes % is shown per variant.")
    if result.get("chair"):
        notes.append("CHAIR recall counts each reference object category once per image and pools counts across images. "
                     "Words is the mean whitespace-delimited word count per caption.")
    note = " ".join(notes)
    css = """body{font:15px system-ui;color:#183149;margin:3% auto;padding:0 20px;max-width:1200px}
    table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;margin-bottom:36px}
    th,td{padding:6px 9px;text-align:right;white-space:nowrap} th:first-child{text-align:left}
    thead,.group{border-bottom:1px solid #cbd0d6}.group th{font-style:italic;padding-top:12px}
    .vcd,.vcd_blur{background:#f3f5f8} tbody tr:not(.group) th{font-weight:400}
    .improved{color:#14663f}.worse{color:#a02e32}p{color:#495662}main{overflow-x:auto}"""
    html_page = ('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" '
                 'content="width=device-width,initial-scale=1"><title>VCD evaluation</title><style>' +
                 css + '</style><main><h1>VCD evaluation</h1>' + "".join(sections) +
                 '<p>' + escape(note) + '</p></main></html>')
    write_file(folder / "comparison.html", html_page)
    write_file(folder / "comparison.json", json.dumps(result, indent=2, allow_nan=False) + "\n")
    print("\n".join(text) + "\n\n" + note)
