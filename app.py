"""
Flask Application - Main API Server
"""
from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import traceback

from model import load_model, preprocess_image, predict, DISEASES
from explainability import generate_gradcam, generate_lime_explanation, generate_integrated_gradients
from report_generator import create_pdf_report

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Configuration
UPLOAD_FOLDER = 'uploads'
REPORT_FOLDER = 'reports'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'dcm'}
MAX_FILE_SIZE = 16 * 1024 * 1024  # 16MB

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['REPORT_FOLDER'] = REPORT_FOLDER
app.config['MAX_CONTENT_LENGTH'] = MAX_FILE_SIZE

# Create necessary folders
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(REPORT_FOLDER, exist_ok=True)

# Load model at startup
print("Loading model...")
model, device = load_model()
print(f"Model loaded on {device}")

def allowed_file(filename):
    """Check if file extension is allowed"""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/')
def index():
    """Serve the main page"""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def api_predict():
    """
    Main prediction endpoint
    Accepts image upload, returns predictions and explanations
    """
    try:
        # Check if file is present
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']
        
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type. Allowed: PNG, JPG, JPEG, DCM'}), 400
        
        # Save uploaded file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        
        print(f"File saved: {filepath}")
        
        # Preprocess image
        image_tensor, original_image = preprocess_image(filepath)
        
        # Make prediction
        predictions = predict(model, image_tensor, device)
        print(f"Predictions: {predictions}")
        
        # Generate explanations
        print("Generating Grad-CAM...")
        gradcam_img = generate_gradcam(model, image_tensor, original_image, device)
        
        print("Generating LIME explanation...")
        lime_img = generate_lime_explanation(model, filepath, device, num_samples=50)
        
        print("Generating Integrated Gradients...")
        ig_img = generate_integrated_gradients(model, image_tensor, device, target_class=0)
        
        # Prepare response
        response = {
            'success': True,
            'predictions': predictions,
            'explanations': {
                'gradcam': gradcam_img,
                'lime': lime_img,
                'integrated_gradients': ig_img
            },
            'filename': filename,
            'diseases': DISEASES
        }
        
        return jsonify(response), 200
    
    except Exception as e:
        print(f"Error in prediction: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/generate-report', methods=['POST'])
def api_generate_report():
    """
    Generate PDF report
    """
    try:
        data = request.json
        
        predictions = data.get('predictions', {})
        filename = data.get('filename', '')
        explanations = data.get('explanations', {})
        
        if not filename:
            return jsonify({'error': 'No filename provided'}), 400
        
        # Get original image path
        original_image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        
        if not os.path.exists(original_image_path):
            return jsonify({'error': 'Original image not found'}), 404
        
        # Generate report
        report_filename = f"report_{filename.rsplit('.', 1)[0]}.pdf"
        report_path = os.path.join(app.config['REPORT_FOLDER'], report_filename)
        
        create_pdf_report(
            predictions=predictions,
            original_image_path=original_image_path,
            explanations=explanations,
            output_path=report_path
        )
        
        return send_file(
            report_path,
            as_attachment=True,
            download_name=report_filename,
            mimetype='application/pdf'
        )
    
    except Exception as e:
        print(f"Error generating report: {str(e)}")
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500

@app.route('/api/health', methods=['GET'])
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'diseases': DISEASES
    }), 200

@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    """Get list of diseases the model can detect"""
    return jsonify({
        'diseases': DISEASES,
        'count': len(DISEASES)
    }), 200

if __name__ == '__main__':
    print("="*50)
    print("Chest X-Ray Explainable AI System")
    print("="*50)
    print(f"Model: DenseNet121")
    print(f"Diseases: {len(DISEASES)}")
    print(f"Device: {device}")
    print("="*50)
    
    app.run(debug=True, host='0.0.0.0', port=5000)