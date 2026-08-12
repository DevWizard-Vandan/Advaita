import os
import re
import base64

def generate_standalone_html(md_path, html_out_path):
    if not os.path.exists(md_path):
        raise FileNotFoundError(f"Markdown file not found: {md_path}")
        
    with open(md_path, 'r', encoding='utf-8') as f:
        md_content = f.read()
        
    # Read logo base64 if present
    logo_path = os.path.join(os.path.dirname(__file__), "..", "..", "logo", "logo.png")
    logo_b64 = ""
    if os.path.exists(logo_path):
        with open(logo_path, "rb") as img_f:
            logo_b64 = base64.b64encode(img_f.read()).decode('utf-8')
            
    # Read chart base64 if present
    chart_path = os.path.join(os.path.dirname(md_path), "ablation_chart.png")
    chart_b64 = ""
    if os.path.exists(chart_path):
        with open(chart_path, "rb") as chart_f:
            chart_b64 = base64.b64encode(chart_f.read()).decode('utf-8')

    html_body = md_content

    # Embed chart image
    if chart_b64:
        html_body = html_body.replace("![Ablation Chart](ablation_chart.png)", f'<div style="text-align:center;margin:20px 0;"><img src="data:image/png;base64,{chart_b64}" style="max-width:100%;height:auto;border-radius:8px;border:1px solid #cbd5e1;box-shadow:0 4px 6px -1px rgba(0,0,0,0.1);"/></div>')
        
    # Replace markdown table syntax with clean HTML table
    def convert_md_table(match):
        lines = [l.strip() for l in match.group(0).strip().split('\n') if l.strip()]
        if len(lines) < 2:
            return match.group(0)
        
        headers = [h.strip() for h in lines[0].strip('|').split('|')]
        rows = []
        for line in lines[2:]: # skip header & separator
            cells = [c.strip() for c in line.strip('|').split('|')]
            rows.append(cells)
            
        html = '<div class="table-container"><table class="report-table"><thead><tr>'
        for h in headers:
            html += f'<th>{h}</th>'
        html += '</tr></thead><tbody>'
        
        for row in rows:
            html += '<tr>'
            for c in row:
                # replace alert badges
                c_formatted = c.replace('🔴 **CRITICAL**', '<span class="badge badge-critical">CRITICAL</span>')
                c_formatted = c_formatted.replace('🟠 **HIGH**', '<span class="badge badge-high">HIGH</span>')
                c_formatted = c_formatted.replace('🟢 **LOW**', '<span class="badge badge-low">LOW</span>')
                c_formatted = c_formatted.replace('⚡', '<span style="color:#eab308">⚡</span>')
                html += f'<td>{c_formatted}</td>'
            html += '</tr>'
        html += '</tbody></table></div>'
        return html

    table_pattern = re.compile(r'(\|.+?\|\n\|[-:\s|]+\|\n(?:\|.+?\|\n?)+)', re.DOTALL)
    html_body = table_pattern.sub(convert_md_table, html_body)

    # Basic markdown text formatting replacements
    html_body = re.sub(r'# (.*?)\n', r'<h1 class="doc-title">\1</h1>\n', html_body, count=1)
    html_body = re.sub(r'## (.*?)\n', r'<h2 class="sec-title">\1</h2>\n', html_body)
    html_body = re.sub(r'### (.*?)\n', r'<h3 class="subsec-title">\1</h3>\n', html_body)
    html_body = re.sub(r'> \*\*Key Discovery:\*\* (.*?)\n', r'<div class="callout callout-discovery"><strong>Key Discovery:</strong> \1</div>\n', html_body)
    html_body = re.sub(r'```text\n([\s\S]*?)\n```', r'<pre class="verdict-box"><code>\1</code></pre>', html_body)

    # Format bold/italic
    html_body = re.sub(r'\*\*(.*?)\*\*', r'<strong>\1</strong>', html_body)
    html_body = re.sub(r'`(.*?)`', r'<code>\1</code>', html_body)

    # Convert simple paragraphs
    paragraphs = html_body.split('\n\n')
    formatted_p = []
    for p in paragraphs:
        p_str = p.strip()
        if not p_str.startswith('<') and not p_str.startswith('---'):
            p_str = f'<p>{p_str}</p>'
        formatted_p.append(p_str)
    html_body = '\n\n'.join(formatted_p)

    template = f"""<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Advaita Customer Report v1.0 — Hardware Feasibility Assessment</title>
    <style>
        :root {{
            --primary: #0f172a;
            --accent: #2563eb;
            --border: #e2e8f0;
            --bg: #ffffff;
            --text: #334155;
            --heading: #0f172a;
        }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
            background-color: var(--bg);
            color: var(--text);
            line-height: 1.6;
            margin: 0;
            padding: 40px 20px;
        }}
        .container {{
            max-width: 900px;
            margin: 0 auto;
            background: #ffffff;
            padding: 40px;
            border-radius: 12px;
            box-shadow: 0 10px 25px -5px rgba(0, 0, 0, 0.05);
            border: 1px solid var(--border);
        }}
        .header-brand {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            border-bottom: 2px solid var(--primary);
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .logo-img {{
            height: 54px;
        }}
        .brand-title {{
            font-size: 24px;
            font-weight: 800;
            letter-spacing: -0.5px;
            color: var(--primary);
        }}
        .doc-title {{
            font-size: 28px;
            font-weight: 800;
            color: var(--heading);
            margin-top: 10px;
            margin-bottom: 10px;
        }}
        .sec-title {{
            font-size: 20px;
            font-weight: 700;
            color: var(--primary);
            border-bottom: 1px solid var(--border);
            padding-bottom: 8px;
            margin-top: 35px;
        }}
        .subsec-title {{
            font-size: 16px;
            font-weight: 700;
            color: var(--heading);
            margin-top: 20px;
        }}
        .verdict-box {{
            background: #0f172a;
            color: #38bdf8;
            padding: 20px;
            border-radius: 8px;
            font-family: "JetBrains Mono", Consolas, monospace;
            font-size: 13px;
            overflow-x: auto;
        }}
        .callout-discovery {{
            background: #eff6ff;
            border-left: 4px solid var(--accent);
            padding: 12px 18px;
            border-radius: 0 8px 8px 0;
            color: #1e40af;
            margin: 20px 0;
        }}
        .table-container {{
            overflow-x: auto;
            margin: 20px 0;
        }}
        .report-table {{
            width: 100%;
            border-collapse: collapse;
            font-size: 14px;
        }}
        .report-table th {{
            background: #f8fafc;
            color: #475569;
            text-align: left;
            padding: 12px;
            font-weight: 700;
            border-bottom: 2px solid var(--border);
        }}
        .report-table td {{
            padding: 12px;
            border-bottom: 1px solid var(--border);
        }}
        .badge {{
            padding: 4px 8px;
            border-radius: 4px;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.5px;
        }}
        .badge-critical {{ background: #fef2f2; color: #dc2626; border: 1px solid #fca5a5; }}
        .badge-high {{ background: #fff7ed; color: #ea580c; border: 1px solid #fdba74; }}
        .badge-low {{ background: #f0fdf4; color: #16a34a; border: 1px solid #86efac; }}
        code {{
            background: #f1f5f9;
            padding: 2px 6px;
            border-radius: 4px;
            font-family: Consolas, monospace;
            font-size: 13px;
            color: #0f172a;
        }}
        .footer-note {{
            margin-top: 50px;
            padding-top: 20px;
            border-top: 1px solid var(--border);
            font-size: 12px;
            color: #64748b;
            text-align: center;
        }}
        @media print {{
            body {{ padding: 0; background: white; }}
            .container {{ box-shadow: none; border: none; padding: 0; max-width: 100%; }}
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header-brand">
            <div>
                <div class="brand-title">ADVAITA SEMICONDUCTOR TECHNOLOGIES</div>
                <div style="font-size:12px;color:#64748b;">Hardware-Aware AIMC Feasibility Engine · Pune, India</div>
            </div>
            {"<img src='data:image/png;base64," + logo_b64 + "' class='logo-img'/>" if logo_b64 else ""}
        </div>
        
        {html_body}
        
        <div class="footer-note">
            Advaita Hardware Feasibility Engine v0.3.1 · Confidential & Proprietary · Prepared for Evaluation Purposes
        </div>
    </div>
</body>
</html>"""

    with open(html_out_path, 'w', encoding='utf-8') as f:
        f.write(template)
    print(f"[SUCCESS] Standalone Customer HTML Report generated at: {html_out_path}")

if __name__ == '__main__':
    md = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "FEASIBILITY_REPORT", "Advaita_Customer_Report_v1.0.md"))
    html = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "FEASIBILITY_REPORT", "Advaita_Customer_Report_v1.0.html"))
    generate_standalone_html(md, html)
