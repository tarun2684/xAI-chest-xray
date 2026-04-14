"""
Flask Application - Main API Server
"""

from flask import Flask, request, jsonify, render_template, send_file
from flask_cors import CORS
import os
from werkzeug.utils import secure_filename
from datetime import datetime
import traceback

from xray_model import load_model, preprocess_image, predict, process_predictions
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

# Load model
print("Loading model...")
model, device = load_model()
print(f"Model loaded on {device}")

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        # File validation
        if 'file' not in request.files:
            return jsonify({'error': 'No file uploaded'}), 400
        
        file = request.files['file']

        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'Invalid file type'}), 400

        # Save file
        filename = secure_filename(file.filename)
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f"{timestamp}_{filename}"
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)

        print(f"📁 File saved: {filepath}")

        # Preprocess
        image_tensor, original_image = preprocess_image(filepath)

        # 🔥 Prediction pipeline
        raw_predictions = predict(model, image_tensor, device)
        result = process_predictions(raw_predictions)

        print("🧠 Raw Predictions:", raw_predictions)
        print("🎯 Final Result:", result)

        # 🔥 Explanations (optional - can disable if slow)
        gradcam_img = generate_gradcam(model, image_tensor, original_image, device)
        lime_img = generate_lime_explanation(model, filepath, device, num_samples=50)
        ig_img = generate_integrated_gradients(model, image_tensor, device, target_class=0)

        # Response
        response = {
            'success': True,
            'result': result,
            'raw_predictions': raw_predictions,
            'explanations': {
                'gradcam': gradcam_img,
                'lime': lime_img,
                'integrated_gradients': ig_img
            },
            'filename': filename,
            'diseases': model.pathologies
        }

        return jsonify(response), 200

    except Exception as e:
        print("❌ Error in prediction:", str(e))
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/generate-report', methods=['POST'])
def api_generate_report():
    try:
        data = request.json

        predictions = data.get('raw_predictions', {})
        filename = data.get('filename', '')
        explanations = data.get('explanations', {})

        if not filename:
            return jsonify({'error': 'No filename provided'}), 400

        original_image_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)

        if not os.path.exists(original_image_path):
            return jsonify({'error': 'Original image not found'}), 404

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
        print("❌ Error generating report:", str(e))
        traceback.print_exc()
        return jsonify({
            'success': False,
            'error': str(e)
        }), 500


@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'diseases': model.pathologies
    }), 200


@app.route('/api/diseases', methods=['GET'])
def get_diseases():
    return jsonify({
        'diseases': model.pathologies,
        'count': len(model.pathologies)
    }), 200


if __name__ == '__main__':
    print("="*50)
    print("Chest X-Ray Explainable AI System")
    print("="*50)
    print(f"Model: TorchXRayVision DenseNet")
    print(f"Diseases: {len(model.pathologies)}")
    print(f"Device: {device}")
    print("="*50)

    app.run(debug=True, host='0.0.0.0', port=5000)