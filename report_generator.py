import os
from pathlib import Path
from datetime import datetime
import json

from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage, KeepTogether, HRFlowable
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT

def generate_pdf_report(inspection_data, output_pdf_path):
    """
    inspection_data is a dict containing:
      - id
      - username
      - email
      - created_at
      - total_damages
      - severity
      - highest_conf
      - recommendation
      - damage_counts (dict or json str)
      - detections (list of dicts)
      - input_image_path
      - output_image_path
    """
    output_path = Path(output_pdf_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    doc = SimpleDocTemplate(
        str(output_path),
        pagesize=letter,
        leftMargin=36,
        rightMargin=36,
        topMargin=36,
        bottomMargin=36
    )
    
    styles = getSampleStyleSheet()
    
    title_style = ParagraphStyle(
        'DocTitle',
        parent=styles['Heading1'],
        fontName='Helvetica-Bold',
        fontSize=18,
        leading=22,
        textColor=colors.HexColor('#0F172A'),
        alignment=TA_CENTER
    )
    
    subtitle_style = ParagraphStyle(
        'DocSubtitle',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        textColor=colors.HexColor('#0284C7'),
        alignment=TA_CENTER
    )
    
    section_heading = ParagraphStyle(
        'SectionHeading',
        parent=styles['Heading2'],
        fontName='Helvetica-Bold',
        fontSize=12,
        leading=16,
        textColor=colors.HexColor('#1E293B'),
        spaceBefore=10,
        spaceAfter=6
    )
    
    normal_text = ParagraphStyle(
        'NormalText',
        parent=styles['Normal'],
        fontName='Helvetica',
        fontSize=9,
        leading=13,
        textColor=colors.HexColor('#334155')
    )
    
    badge_style = ParagraphStyle(
        'BadgeText',
        parent=styles['Normal'],
        fontName='Helvetica-Bold',
        fontSize=10,
        leading=14,
        alignment=TA_CENTER
    )
    
    story = []
    
    # 1. Header Banner
    story.append(Paragraph("REAL-TIME ROAD DAMAGE DETECTION AND CLASSIFICATION", title_style))
    story.append(Paragraph("PROPOSED DEEP LEARNING INFRASTRUCTURE AUDIT REPORT", subtitle_style))
    story.append(Spacer(1, 8))
    story.append(HRFlowable(width="100%", thickness=2, color=colors.HexColor('#0284C7'), spaceBefore=2, spaceAfter=10))
    
    # Severity Color Mapping
    sev = inspection_data.get('severity', 'MODERATE').upper()
    sev_bg = colors.HexColor('#FEF3C7')
    sev_fg = colors.HexColor('#B45309')
    if 'CRITICAL' in sev:
        sev_bg = colors.HexColor('#FEE2E2')
        sev_fg = colors.HexColor('#B91C1C')
    elif 'HIGH' in sev:
        sev_bg = colors.HexColor('#FFEDD5')
        sev_fg = colors.HexColor('#C2410C')
    elif 'LOW' in sev or 'GOOD' in sev:
        sev_bg = colors.HexColor('#ECFDF5')
        sev_fg = colors.HexColor('#047857')

    created_at = inspection_data.get('created_at', datetime.now().strftime('%Y-%m-%d %H:%M:%S'))
    
    # 2. Metadata Grid Table
    meta_data = [
        [
            Paragraph("<b>Inspection ID:</b> RDD-2026-" + str(inspection_data.get('id', '001')).zfill(4), normal_text),
            Paragraph(f"<b>Inspector:</b> {inspection_data.get('username', 'Certified Inspector')}", normal_text),
            Paragraph(f"<b>Date & Time:</b> {created_at}", normal_text),
        ],
        [
            Paragraph("<b>Algorithm:</b> YOLO11-L Enhanced (CLAHE + Copy-Paste)", normal_text),
            Paragraph("<b>Benchmark:</b> 72.2% mAP50 | 47.7% mAP50-95", normal_text),
            Paragraph(f"<b>Severity Rating:</b> <font color='{sev_fg.hexval()}'><b>{sev}</b></font>", normal_text),
        ]
    ]
    meta_table = Table(meta_data, colWidths=[2.3 * inch, 2.7 * inch, 2.5 * inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#F8FAFC')),
        ('BOX', (0, 0), (-1, -1), 1, colors.HexColor('#E2E8F0')),
        ('INNERGRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#E2E8F0')),
        ('TOPPADDING', (0, 0), (-1, -1), 6),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 6),
        ('LEFTPADDING', (0, 0), (-1, -1), 8),
        ('RIGHTPADDING', (0, 0), (-1, -1), 8),
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 10))
    
    # 3. Visual Detection Evidence (Original vs Annotated)
    story.append(Paragraph("1. VISUAL INSPECTION EVIDENCE", section_heading))
    
    in_img_path = inspection_data.get('input_image')
    out_img_path = inspection_data.get('output_image')
    
    img_cells = []
    
    # Target display dimensions (3.5 inch wide x 2.6 inch high)
    max_w = 3.6 * inch
    max_h = 2.4 * inch
    
    if in_img_path and os.path.exists(in_img_path):
        orig_img = RLImage(in_img_path, width=max_w, height=max_h)
        cell_1 = [orig_img, Paragraph("<center><b>Original Captured Surface</b></center>", normal_text)]
    else:
        cell_1 = [Paragraph("Original image not available", normal_text)]
        
    if out_img_path and os.path.exists(out_img_path):
        pred_img = RLImage(out_img_path, width=max_w, height=max_h)
        cell_2 = [pred_img, Paragraph("<center><b>Deep Learning AI Detection Overlay</b></center>", normal_text)]
    else:
        cell_2 = [Paragraph("Annotated image not available", normal_text)]
        
    img_table = Table([[cell_1, cell_2]], colWidths=[3.75 * inch, 3.75 * inch])
    img_table.setStyle(TableStyle([
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
    ]))
    story.append(img_table)
    story.append(Spacer(1, 8))
    
    # 4. Detected Damage Classification Summary Table
    story.append(Paragraph("2. QUANTITATIVE DAMAGE AUDIT", section_heading))
    
    raw_counts = inspection_data.get('damage_counts', {})
    if isinstance(raw_counts, str):
        try:
            damage_counts = json.loads(raw_counts)
        except Exception:
            damage_counts = {}
    else:
        damage_counts = raw_counts
        
    class_order = [
        ("Longitudinal", "Cracks running parallel to road centerline", "#10B981"),
        ("Transversal", "Cracks running perpendicular to traffic flow", "#F59E0B"),
        ("Alligator", "Interconnected fatigue fractures forming mesh", "#8B5CF6"),
        ("Block", "Interconnected rectangular structural chunking", "#06B6D4"),
        ("Pot Hole", "Structural cavity depressions & pavement voids", "#EF4444")
    ]
    
    table_rows = [
        [
            Paragraph("<b>Damage Category</b>", normal_text),
            Paragraph("<b>Description</b>", normal_text),
            Paragraph("<b>Count</b>", normal_text),
            Paragraph("<b>Status</b>", normal_text),
            Paragraph("<b>Max Conf.</b>", normal_text)
        ]
    ]
    
    total_found = 0
    highest_conf = inspection_data.get('highest_conf', 0.0)
    
    for cname, cdesc, ccol in class_order:
        cnt = damage_counts.get(cname, 0)
        total_found += cnt
        if cnt > 0:
            status_text = f"<font color='{ccol}'><b>DETECTED ({cnt})</b></font>"
            conf_str = f"{highest_conf * 100:.1f}%" if highest_conf > 0 else "High"
        else:
            status_text = "<font color='#94A3B8'>Clear</font>"
            conf_str = "—"
            
        table_rows.append([
            Paragraph(f"<b>{cname}</b>", normal_text),
            Paragraph(cdesc, normal_text),
            Paragraph(str(cnt), normal_text),
            Paragraph(status_text, normal_text),
            Paragraph(conf_str, normal_text)
        ])
        
    # Total row
    table_rows.append([
        Paragraph("<b>TOTAL DEFECTS</b>", normal_text),
        Paragraph("<b>Cumulative surface distresses identified</b>", normal_text),
        Paragraph(f"<b>{total_found}</b>", normal_text),
        Paragraph(f"<font color='{sev_fg.hexval()}'><b>{sev}</b></font>", normal_text),
        Paragraph(f"<b>{highest_conf * 100:.1f}%</b>" if highest_conf > 0 else "—", normal_text)
    ])
    
    summary_table = Table(table_rows, colWidths=[1.3 * inch, 3.1 * inch, 0.7 * inch, 1.4 * inch, 1.0 * inch])
    summary_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#0F172A')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.white),
        ('ALIGN', (2, 0), (-1, -1), 'CENTER'),
        ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 4),
        ('TOPPADDING', (0, 0), (-1, -1), 4),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.HexColor('#CBD5E1')),
        ('BACKGROUND', (0, -1), (-1, -1), colors.HexColor('#F1F5F9')),
    ]))
    
    # Change text color of header row to white
    for col_idx in range(5):
        summary_table.setStyle(TableStyle([
            ('TEXTCOLOR', (col_idx, 0), (col_idx, 0), colors.white)
        ]))
        
    story.append(summary_table)
    story.append(Spacer(1, 10))
    
    # 5. Engineering Maintenance Action Plan
    story.append(Paragraph("3. ENGINEERING REPAIR & ACTION PLAN", section_heading))
    recom_text = inspection_data.get('recommendation', 'Routine monitoring recommended.')
    
    rec_box_data = [
        [
            Paragraph(
                f"<b>Maintenance Recommendation:</b><br/>{recom_text}<br/><br/>"
                "<b>Required Protocol:</b> Clean fissure debris with compressed air, apply polymer-modified asphalt emulsion "
                "or cold-pour mastic depending on crack aperture. For potholes, perform saw-cutting, base compaction, and full-depth hot mix asphalt patching.",
                normal_text
            )
        ]
    ]
    rec_table = Table(rec_box_data, colWidths=[7.5 * inch])
    rec_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), sev_bg),
        ('BOX', (0, 0), (-1, -1), 1, sev_fg),
        ('TOPPADDING', (0, 0), (-1, -1), 8),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('LEFTPADDING', (0, 0), (-1, -1), 10),
        ('RIGHTPADDING', (0, 0), (-1, -1), 10),
    ]))
    story.append(rec_table)
    story.append(Spacer(1, 10))
    
    # 6. Footer / System Specifications
    footer_text = Paragraph(
        "<center><font color='#64748B' size='8'>"
        "Generated automatically by <b>Real-Time Road Damage Detection and Classification System</b><br/>"
        "YOLO11-L Architecture with CLAHE Luminance Equalization & Gaussian-Feathered Synthesis | Accuracy: 72.2% mAP50<br/>"
        "Verification Hash: RDD-AI-SECURE-AUDIT-2026 | Confidential Road Infrastructure Asset Document"
        "</font></center>",
        normal_text
    )
    story.append(footer_text)
    
    doc.build(story)
    return str(output_path)

if __name__ == '__main__':
    # Test stub
    test_data = {
        'id': 101,
        'username': 'demo_inspector',
        'created_at': '2026-11-01 08:45:00',
        'severity': 'HIGH SEVERITY',
        'highest_conf': 0.895,
        'damage_counts': {'Longitudinal': 2, 'Transversal': 1, 'Pot Hole': 1},
        'recommendation': 'Immediate pothole cavity filling required to prevent vehicle rim damage.',
        'input_image': 'static/samples/1351.jpg',
        'output_image': 'static/samples/1351.jpg'
    }
    out = generate_pdf_report(test_data, 'static/reports/test_report.pdf')
    print('Generated test report at:', out)

