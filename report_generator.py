"""
PDF Report Generation
"""
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from datetime import datetime
import io
import base64
from PIL import Image as PILImage

def create_pdf_report(predictions, original_image_path, explanations, output_path):
    """
    Generate comprehensive PDF report
    
    Args:
        predictions: Dictionary of disease predictions
        original_image_path: Path to original X-ray image
        explanations: Dictionary with base64 encoded explanation images
        output_path: Where to save PDF
    
    Returns:
        Path to generated PDF
    """
    # Create PDF
    doc = SimpleDocTemplate(output_path, pagesize=letter)
    story = []
    styles = getSampleStyleSheet()
    
    # Custom styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        textColor=colors.HexColor('#1a73e8'),
        spaceAfter=30,
        alignment=TA_CENTER
    )
    
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        textColor=colors.HexColor('#1a73e8'),
        spaceAfter=12,
        spaceBefore=12
    )
    
    # Title
    title = Paragraph("Chest X-Ray Analysis Report", title_style)
    story.append(title)
    story.append(Spacer(1, 0.2*inch))
    
    # Report metadata
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    meta_data = [
        ['Report Generated:', timestamp],
        ['Model:', 'DenseNet121 Multi-Label Classifier'],
        ['Diseases Analyzed:', '8 Thoracic Conditions']
    ]
    
    meta_table = Table(meta_data, colWidths=[2*inch, 4*inch])
    meta_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (0, -1), colors.HexColor('#f0f0f0')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 0.5, colors.grey)
    ]))
    story.append(meta_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Original X-Ray
    story.append(Paragraph("Original Chest X-Ray", heading_style))
    try:
        img = Image(original_image_path, width=3*inch, height=3*inch)
        story.append(img)
    except:
        story.append(Paragraph("Image could not be loaded", styles['Normal']))
    story.append(Spacer(1, 0.3*inch))
    
    # Predictions
    story.append(Paragraph("Disease Detection Results", heading_style))
    
    # Sort predictions by probability
    sorted_predictions = sorted(predictions.items(), key=lambda x: x[1], reverse=True)
    
    pred_data = [['Disease', 'Probability', 'Risk Level']]
    for disease, prob in sorted_predictions:
        percentage = f"{prob*100:.1f}%"
        
        # Determine risk level
        if prob > 0.7:
            risk = "HIGH"
            risk_color = colors.red
        elif prob > 0.4:
            risk = "MEDIUM"
            risk_color = colors.orange
        else:
            risk = "LOW"
            risk_color = colors.green
        
        pred_data.append([disease, percentage, risk])
    
    pred_table = Table(pred_data, colWidths=[2*inch, 1.5*inch, 1.5*inch])
    pred_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#1a73e8')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 10),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 8),
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('ROWBACKGROUNDS', (0, 1), (-1, -1), [colors.white, colors.HexColor('#f0f0f0')])
    ]))
    story.append(pred_table)
    story.append(Spacer(1, 0.3*inch))
    
    # Explainability section
    story.append(PageBreak())
    story.append(Paragraph("Explainable AI Visualizations", heading_style))
    story.append(Paragraph(
        "The following visualizations show which regions of the X-ray influenced the AI's predictions:",
        styles['Normal']
    ))
    story.append(Spacer(1, 0.2*inch))
    
    # Grad-CAM
    story.append(Paragraph("1. Grad-CAM (Gradient-weighted Class Activation Mapping)", heading_style))
    story.append(Paragraph(
        "Highlights the most important regions using gradients. Warmer colors indicate higher importance.",
        styles['Normal']
    ))
    if 'gradcam' in explanations:
        story.append(base64_to_image(explanations['gradcam'], width=4*inch, height=4*inch))
    story.append(Spacer(1, 0.3*inch))
    
    # LIME
    story.append(Paragraph("2. LIME (Local Interpretable Model-agnostic Explanations)", heading_style))
    story.append(Paragraph(
        "Shows which superpixel regions contribute positively (green) or negatively (red) to predictions.",
        styles['Normal']
    ))
    if 'lime' in explanations:
        story.append(base64_to_image(explanations['lime'], width=4*inch, height=4*inch))
    story.append(Spacer(1, 0.3*inch))
    
    # Integrated Gradients
    story.append(Paragraph("3. Integrated Gradients", heading_style))
    story.append(Paragraph(
        "Pixel-level attribution showing cumulative contribution of each pixel to the prediction.",
        styles['Normal']
    ))
    if 'integrated_gradients' in explanations:
        story.append(base64_to_image(explanations['integrated_gradients'], width=4*inch, height=4*inch))
    
    # Disclaimer
    story.append(Spacer(1, 0.5*inch))
    disclaimer_style = ParagraphStyle(
        'Disclaimer',
        parent=styles['Normal'],
        fontSize=9,
        textColor=colors.HexColor('#666666'),
        alignment=TA_CENTER
    )
    story.append(Paragraph(
        "<b>DISCLAIMER:</b> This report is generated by an AI system for educational and research purposes only. "
        "It should NOT be used for clinical diagnosis. Always consult qualified healthcare professionals.",
        disclaimer_style
    ))
    
    # Build PDF
    doc.build(story)
    return output_path

def base64_to_image(base64_string, width=4*inch, height=4*inch):
    """Convert base64 string to ReportLab Image"""
    try:
        img_data = base64.b64decode(base64_string)
        img_buffer = io.BytesIO(img_data)
        return Image(img_buffer, width=width, height=height)
    except:
        return Paragraph("Visualization unavailable", getSampleStyleSheet()['Normal'])

# For testing
if __name__ == "__main__":
    print("Report generator loaded successfully")