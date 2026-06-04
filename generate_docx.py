from docx import Document
from docx.shared import Pt, Inches, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.enum.table import WD_ALIGN_VERTICAL
import re
import os

def set_font_times_new_roman(run, size=12, bold=False, italic=False, color=None):
    run.font.name = 'Times New Roman'
    r = run._element
    r.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.italic = italic
    if color:
        run.font.color.rgb = color

def generate_report():
    md_file = "FINAL_ACADEMIC_REPORT.md"
    if not os.path.exists(md_file):
        print(f"Error: {md_file} not found.")
        return

    with open(md_file, "r", encoding="utf-8") as f:
        content = f.read()

    doc = Document()
    
    # Set default style to Times New Roman
    style = doc.styles['Normal']
    font = style.font
    font.name = 'Times New Roman'
    font.size = Pt(12)

    lines = content.split('\n')
    
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        if not line:
            i += 1
            continue
            
        # Handle Headings
        if line.startswith('# '):
            p = doc.add_heading('', level=1)
            run = p.add_run(line[2:])
            set_font_times_new_roman(run, size=18, bold=True)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif line.startswith('## '):
            p = doc.add_heading('', level=2)
            run = p.add_run(line[3:])
            set_font_times_new_roman(run, size=14, bold=True)
        elif line.startswith('### '):
            p = doc.add_heading('', level=3)
            run = p.add_run(line[4:])
            set_font_times_new_roman(run, size=12, bold=True)
        
        # Handle Image Placeholders
        elif '[INSERT FIG 1' in line:
            if os.path.exists('sentiment_distribution.png'):
                doc.add_picture('sentiment_distribution.png', width=Inches(5.5))
                last_p = doc.paragraphs[-1]
                last_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                caption = doc.add_paragraph("Figure 1: Sentiment Polarity Distribution across the 21-language M-ABSA Corpus")
                caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in caption.runs:
                    set_font_times_new_roman(run, size=10, italic=True)
            else:
                doc.add_paragraph("[Image: sentiment_distribution.png missing]").alignment = WD_ALIGN_PARAGRAPH.CENTER
        
        elif '[INSERT FIG 2' in line:
            if os.path.exists('top_aspects.png'):
                doc.add_picture('top_aspects.png', width=Inches(5.5))
                last_p = doc.paragraphs[-1]
                last_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                caption = doc.add_paragraph("Figure 2: Distribution of the 15 Most Frequent Aspect Terms in the Dataset")
                caption.alignment = WD_ALIGN_PARAGRAPH.CENTER
                for run in caption.runs:
                    set_font_times_new_roman(run, size=10, italic=True)
            else:
                doc.add_paragraph("[Image: top_aspects.png missing]").alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Clean Table Parsing
        elif '|' in line and i + 1 < len(lines) and '|' in lines[i+1] and '-' in lines[i+1]:
            # This is a table header
            headers = [c.strip() for c in line.split('|') if c.strip()]
            i += 2 # Skip header and separator line
            
            rows = []
            while i < len(lines) and '|' in lines[i]:
                row_data = [c.strip() for c in lines[i].split('|') if c.strip()]
                if row_data:
                    rows.append(row_data)
                i += 1
            
            if headers:
                table = doc.add_table(rows=1, cols=len(headers))
                table.style = 'Table Grid'
                table.alignment = WD_ALIGN_PARAGRAPH.CENTER
                
                # Header formatting
                hdr_cells = table.rows[0].cells
                for idx, h_text in enumerate(headers):
                    hdr_cells[idx].text = h_text
                    hdr_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                    for paragraph in hdr_cells[idx].paragraphs:
                        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                        for run in paragraph.runs:
                            set_font_times_new_roman(run, bold=True)
                
                # Rows formatting
                for r_data in rows:
                    row_cells = table.add_row().cells
                    for idx, r_text in enumerate(r_data):
                        if idx < len(row_cells):
                            row_cells[idx].text = r_text
                            row_cells[idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER
                            for paragraph in row_cells[idx].paragraphs:
                                paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
                                for run in paragraph.runs:
                                    set_font_times_new_roman(run)
            continue # Already advanced i

        # Handle Bullet points
        elif line.startswith('- ') or line.startswith('* '):
            p = doc.add_paragraph('', style='List Bullet')
            # Handle bolds in bullets
            parts = re.split(r'(\*\*.*?\*\*)', line[2:])
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    run = p.add_run(part)
                set_font_times_new_roman(run)
        
        # Handle Regular Text (with bolds)
        else:
            p = doc.add_paragraph()
            parts = re.split(r'(\*\*.*?\*\*)', line)
            for part in parts:
                if part.startswith('**') and part.endswith('**'):
                    run = p.add_run(part[2:-2])
                    run.bold = True
                else:
                    run = p.add_run(part)
                set_font_times_new_roman(run)
        
        i += 1

    output_file = "Final_Project_Report_IEEE.docx"
    doc.save(output_file)
    print(f"Professional Report generated: {output_file}")

if __name__ == "__main__":
    generate_report()
